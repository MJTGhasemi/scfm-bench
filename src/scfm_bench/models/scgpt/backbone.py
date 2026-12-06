"""scGPT on PyTorch: load the checkpoint, embed cells, fine-tune for annotation.

Imports torch and scgpt, so it is only importable in the scGPT environment
(`envs/scgpt`). Everything here mirrors scGPT's own code at commit cebd6fa:
`tasks/cell_emb.py` for embeddings and `tutorials/Tutorial_Annotation.ipynb` for
fine-tuning (docs/DECISIONS.md, Stage 5, lists every difference).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from scfm_bench.models.scgpt.tokens import Float32Array, IntArray, pad_tokens

logger = logging.getLogger(__name__)

PAD_TOKEN = "<pad>"
CLS_TOKEN = "<cls>"
SPECIAL_TOKENS = (PAD_TOKEN, CLS_TOKEN, "<eoc>")
CHECKPOINT_FILES = ("args.json", "best_model.pt", "vocab.json")
Tokens = Sequence[tuple[IntArray, Float32Array]]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Checkpoint:
    """The files of a pretrained scGPT checkpoint, verified against expected hashes."""

    directory: Path
    args: dict[str, Any]
    vocab: Any  # scgpt.tokenizer.GeneVocab
    sha256: dict[str, str]

    @property
    def pad_id(self) -> int:
        return int(self.vocab[PAD_TOKEN])

    @property
    def cls_id(self) -> int:
        return int(self.vocab[CLS_TOKEN])

    @property
    def pad_value(self) -> float:
        return float(self.args["pad_value"])


def load_checkpoint(directory: Path, expected_sha256: dict[str, str]) -> Checkpoint:
    """Read args.json and vocab.json and check every file's SHA-256.

    Raises:
        ValueError: if a file is missing or its hash differs from `expected_sha256`.
    """
    from scgpt.tokenizer import GeneVocab

    hashes = {}
    for name in CHECKPOINT_FILES:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"checkpoint file missing: {path}")
        hashes[name] = file_sha256(path)
        if hashes[name] != expected_sha256.get(name):
            raise ValueError(
                f"{path} has SHA-256 {hashes[name]}, expected {expected_sha256.get(name)}"
            )
    vocab = GeneVocab.from_file(directory / "vocab.json")
    for token in SPECIAL_TOKENS:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab[PAD_TOKEN])
    args = json.loads((directory / "args.json").read_text())
    return Checkpoint(directory, args, vocab, hashes)


def build_model(
    ckpt: Checkpoint,
    *,
    n_cls: int,
    dropout: float,
    do_mvc: bool,
    use_flash_attn: bool,
    trainable_prefixes: Sequence[str],
) -> Any:
    """A scgpt TransformerModel (untyped, hence Any) with the checkpoint's weights, on CPU.

    Settings follow the annotation tutorial (fine-tuning) or `embed_data` (embedding).

    Raises:
        RuntimeError: if a parameter outside `trainable_prefixes` was not loaded from the
            checkpoint. scGPT's `load_pretrained` silently skips keys whose name or shape
            does not match, which would leave pretrained layers at random initialisation.
    """
    from scgpt.model import TransformerModel
    from scgpt.utils import load_pretrained

    a = ckpt.args
    model = TransformerModel(
        len(ckpt.vocab),
        a["embsize"],
        a["nheads"],
        a["d_hid"],
        a["nlayers"],
        nlayers_cls=a["n_layers_cls"],
        n_cls=n_cls,
        vocab=ckpt.vocab,
        dropout=dropout,
        pad_token=PAD_TOKEN,
        pad_value=a["pad_value"],
        do_mvc=do_mvc,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        input_emb_style="continuous",
        n_input_bins=a["n_bins"],
        cell_emb_style="cls",
        mvc_decoder_style="inner product",
        explicit_zero_prob=False,
        use_fast_transformer=use_flash_attn,
        fast_transformer_backend="flash",
        pre_norm=False,
    )
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    state = torch.load(ckpt.directory / "best_model.pt", map_location="cpu", weights_only=True)
    load_pretrained(model, state, verbose=False)
    after = model.state_dict()
    not_loaded = sorted(k for k in before if torch.equal(before[k], after[k]))
    unexpected = [k for k in not_loaded if not k.startswith(tuple(trainable_prefixes))]
    if unexpected:
        raise RuntimeError(
            f"{len(unexpected)} parameters were not loaded from the checkpoint, "
            f"for example {unexpected[:5]}"
        )
    logger.info(
        "loaded %d of %d tensors from the checkpoint; left at initialisation: %s",
        len(before) - len(not_loaded),
        len(before),
        not_loaded,
    )
    return model


def _batches(n: int, size: int) -> list[slice]:
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def _to_device(
    tokens: Tokens, ckpt: Checkpoint, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    genes, values = pad_tokens(tokens, ckpt.pad_id, ckpt.pad_value)
    gene_t = torch.from_numpy(genes).to(device)
    value_t = torch.from_numpy(values).to(device)
    return gene_t, value_t, gene_t.eq(ckpt.pad_id)


def embed(
    model: Any, ckpt: Checkpoint, tokens: Tokens, batch_size: int, device: torch.device
) -> npt.NDArray[np.float32]:
    """L2-normalised <cls> embeddings, as `scgpt.tasks.get_batch_cell_embeddings`."""
    model.eval()
    out = np.zeros((len(tokens), int(ckpt.args["embsize"])), dtype=np.float32)
    # A `with` block, not the @torch.no_grad() decorator: the decorator is untyped where
    # torch is not installed (CI), which strict mypy rejects.
    with torch.no_grad():
        for part in _batches(len(tokens), batch_size):
            genes, values, mask = _to_device(tokens[part], ckpt, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                encoded = model._encode(genes, values, src_key_padding_mask=mask, batch_labels=None)
            out[part] = encoded[:, 0, :].float().cpu().numpy()
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("a cell embedding has norm zero")
    return np.asarray(out / norms, dtype=np.float32)


def predict_logits(
    model: Any,
    ckpt: Checkpoint,
    tokens: Tokens,
    batch_size: int,
    device: torch.device,
    amp: bool,
) -> npt.NDArray[np.float32]:
    """Classifier logits per cell, in float32."""
    model.eval()
    chunks = []
    with torch.no_grad():  # not a decorator; see `embed`
        for part in _batches(len(tokens), batch_size):
            genes, values, mask = _to_device(tokens[part], ckpt, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                output = model(genes, values, src_key_padding_mask=mask, CLS=True)
            chunks.append(output["cls_output"].float().cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


@dataclass(frozen=True)
class FineTuneSettings:
    """The annotation tutorial's optimiser and schedule, expressed in optimizer steps.

    The learning rate is multiplied by `schedule_ratio` every `decay_every` steps. At full
    data `decay_every` is one epoch, which is the tutorial's StepLR(step_size=1 epoch).
    """

    lr: float
    batch_size: int
    total_steps: int
    decay_every: int
    schedule_ratio: float
    adam_eps: float
    grad_clip: float
    amp: bool
    eval_batch_size: int
    seed: int
    class_weights: tuple[float, ...] | None = None


@dataclass
class FineTuneResult:
    state_dict: dict[str, torch.Tensor]
    # 1-based epoch of the kept model; None when the last step is kept (no validation).
    best_epoch: int | None
    history: list[dict[str, float]] = field(default_factory=list)


def _val_loss(
    model: Any,
    ckpt: Checkpoint,
    tokens: Tokens,
    labels: npt.NDArray[np.int64],
    settings: FineTuneSettings,
    device: torch.device,
) -> tuple[float, float]:
    logits = predict_logits(model, ckpt, tokens, settings.eval_batch_size, device, settings.amp)
    tensor = torch.from_numpy(logits)
    target = torch.from_numpy(labels)
    loss = float(nn.functional.cross_entropy(tensor, target).item())
    error = float((tensor.argmax(1) != target).float().mean().item())
    return loss, error


def fine_tune(
    model: Any,
    ckpt: Checkpoint,
    train_tokens: Tokens,
    train_labels: npt.NDArray[np.int64],
    settings: FineTuneSettings,
    device: torch.device,
    val: tuple[Tokens, npt.NDArray[np.int64]] | None = None,
) -> FineTuneResult:
    """Fine-tune all weights with the cell-type classification loss only.

    Training order: one seeded shuffle of the training cells, then the same order every
    pass (the tutorial shuffles once with `train_test_split` and uses `shuffle=False`).
    With `val`, the model with the lowest validation loss at the end of an epoch
    (`decay_every` steps) is kept, as in the tutorial; without it, the last step is kept.
    """
    seed_everything(settings.seed)
    model.to(device)
    order = np.random.default_rng(settings.seed).permutation(len(train_tokens))
    batches = _batches(len(order), settings.batch_size)
    weight = (
        None
        if settings.class_weights is None
        else torch.tensor(settings.class_weights, dtype=torch.float32, device=device)
    )
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr, eps=settings.adam_eps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: settings.schedule_ratio ** (step // settings.decay_every)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=settings.amp)
    labels_t = torch.from_numpy(train_labels)

    result = FineTuneResult(state_dict={}, best_epoch=None)
    best_loss = float("inf")
    step, running, epoch_start = 0, 0.0, time.perf_counter()
    while step < settings.total_steps:
        for part in batches:
            if step >= settings.total_steps:
                break
            model.train()
            idx = order[part]
            genes, values, mask = _to_device([train_tokens[i] for i in idx], ckpt, device)
            target = labels_t[idx].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=settings.amp):
                output = model(genes, values, src_key_padding_mask=mask, CLS=True)
                loss = criterion(output["cls_output"], target)
            model.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += float(loss.item())
            if step % settings.decay_every == 0 or step == settings.total_steps:
                epoch = (step + settings.decay_every - 1) // settings.decay_every
                record: dict[str, float] = {
                    "epoch": epoch,
                    "step": step,
                    "train_loss": running / (step - (epoch - 1) * settings.decay_every),
                    "lr_next": float(scheduler.get_last_lr()[0]),
                    "seconds": time.perf_counter() - epoch_start,
                }
                if val is not None:
                    val_loss, val_err = _val_loss(model, ckpt, val[0], val[1], settings, device)
                    record.update(val_loss=val_loss, val_err=val_err)
                    if val_loss < best_loss:
                        best_loss, result.best_epoch = val_loss, epoch
                        result.state_dict = copy.deepcopy(
                            {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        )
                result.history.append(record)
                logger.info("fine-tune %s", record)
                running, epoch_start = 0.0, time.perf_counter()
    if val is None:
        result.state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return result


def cuda_device() -> torch.device:
    """The GPU. scGPT runs here never fall back to CPU silently.

    Raises:
        RuntimeError: if CUDA is not available.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("scGPT runs need a CUDA GPU; torch.cuda.is_available() is False")
    return torch.device("cuda")
