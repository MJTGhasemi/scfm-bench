"""Geneformer on PyTorch: load the pretrained checkpoint and embed tokenized cells.

Imports torch and transformers, so it is only importable in the Geneformer environment
(`envs/geneformer`). It mirrors Geneformer's `EmbExtractor` with its defaults
(geneformer/emb_extractor.py and perturber_utils.py at the pinned revision):
`model_type="Pretrained"` loads `BertForMaskedLM` in eval mode at full precision;
`emb_mode="cls"` takes the `<cls>` position; `emb_layer=-1` takes hidden state
`n_layers - 1`, the output of the second-to-last layer. Cells are padded to the longest
cell of their batch with `<pad>` and an attention mask. Batches are built from cells sorted
by length, longest first, as `downsample_and_sort` does. The masked-LM head is not run:
the hidden states come from the encoder alone, which is what the head would read.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from scfm_bench.models.geneformer.genes import file_sha256

logger = logging.getLogger(__name__)

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"


def cuda_device() -> torch.device:
    """The GPU. Geneformer runs never fall back to CPU silently.

    Raises:
        RuntimeError: if CUDA is not available.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Geneformer runs need a CUDA GPU; torch.cuda.is_available() is False")
    return torch.device("cuda")


def check_files(directory: Path, expected_sha256: dict[str, str]) -> None:
    """Check the SHA-256 of every checkpoint file named in `expected_sha256`.

    Raises:
        ValueError: if a file is missing or differs.
    """
    for name, expected in expected_sha256.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"checkpoint file {path} is missing")
        found = file_sha256(path)
        if found != expected:
            raise ValueError(f"{path} has SHA-256 {found}, expected {expected}")


def load_encoder(directory: Path, expected_sha256: dict[str, str], device: torch.device) -> Any:
    """The pretrained BertForMaskedLM's encoder, every weight loaded, eval mode, on `device`.

    Raises:
        ValueError: on a hash mismatch, or if any weight is missing or unexpected.
    """
    from transformers import BertForMaskedLM

    if CONFIG_FILE not in expected_sha256 or WEIGHTS_FILE not in expected_sha256:
        raise ValueError(f"expected hashes for {CONFIG_FILE} and {WEIGHTS_FILE}")
    check_files(directory, expected_sha256)
    model, info = BertForMaskedLM.from_pretrained(
        str(directory),
        output_hidden_states=True,
        output_attentions=False,
        output_loading_info=True,
    )
    problems = {k: v for k, v in info.items() if v}
    if problems:
        raise ValueError(f"checkpoint did not load cleanly: {problems}")
    model.eval()
    return model.bert.to(device)


def n_layers(encoder: Any) -> int:
    return int(encoder.config.num_hidden_layers)


def embed_cls(
    encoder: Any,
    tokens: Sequence[npt.NDArray[np.int64]],
    *,
    pad_id: int,
    cls_id: int,
    emb_layer: int,
    batch_size: int,
    device: torch.device,
) -> npt.NDArray[np.float32]:
    """`<cls>` embeddings of `tokens` (rows in input order) from hidden state
    `n_layers + emb_layer`, as `EmbExtractor(emb_mode="cls", emb_layer=emb_layer)`.

    Raises:
        ValueError: if a cell does not start with `<cls>` or is longer than the model input.
    """
    max_input = int(encoder.config.max_position_embeddings)
    for i, t in enumerate(tokens):
        if t[0] != cls_id:
            raise ValueError(f"cell {i} does not start with <cls>")
        if len(t) > max_input:
            raise ValueError(f"cell {i} has {len(t)} tokens; the model takes {max_input}")
    layer = n_layers(encoder) + emb_layer
    lengths = np.asarray([len(t) for t in tokens])
    # Longest first, as downsample_and_sort; a stable sort keeps input order among equals.
    order = np.argsort(-lengths, kind="stable")
    out = np.zeros((len(tokens), int(encoder.config.hidden_size)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            width = int(lengths[idx].max())
            ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                ids[row, : lengths[i]] = torch.from_numpy(tokens[i])
                mask[row, : lengths[i]] = 1
            outputs = encoder(input_ids=ids.to(device), attention_mask=mask.to(device))
            out[idx] = outputs.hidden_states[layer][:, 0, :].float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("an embedding has a non-finite value")
    return out
