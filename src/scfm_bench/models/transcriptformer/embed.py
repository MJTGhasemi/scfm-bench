"""TranscriptFormer embeddings, from the package's own functions. Runs in its environment.

  python -m scfm_bench.models.transcriptformer.embed \
      --model configs/models/transcriptformer_knn.yaml --input <npz>

The model is built as `transcriptformer.model.inference.run_inference` builds it, from the
package's inference config merged with the checkpoint's, and cells go through the package's
`process_batch` and `Transcriptformer.inference`. The package loads a whole file as a dense
matrix; here each batch is made dense on its own. Genes without an Ensembl ID are left out
first, because the package refuses a repeated (empty) ID.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import transcriptformer
from omegaconf import OmegaConf
from transcriptformer.data.dataclasses import BatchData
from transcriptformer.data.dataloader import process_batch
from transcriptformer.model.model import Transcriptformer
from transcriptformer.tokenizer.tokenizer import BatchGeneTokenizer, BatchObsTokenizer
from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings

from scfm_bench.config import read_yaml_mapping
from scfm_bench.models.frozen.driver import fill_and_seal
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.geneformer.genes import file_sha256
from scfm_bench.models.transcriptformer.settings import (
    TfCheckpoint,
    TfEmbedSettings,
    assay_labels,
    tf_key,
)

logger = logging.getLogger(__name__)

# As transcriptformer.model.inference sets it at import.
torch.set_float32_matmul_precision("high")


def official_config(ckpt: TfCheckpoint, settings: TfEmbedSettings) -> Any:
    """The configuration `transcriptformer.cli.inference.main` would run with."""
    package = Path(transcriptformer.__file__).parent
    defaults = OmegaConf.load(package / "cli" / "conf" / "inference_config.yaml")
    defaults.pop("defaults", None)
    trained = OmegaConf.create(json.loads((ckpt.checkpoint_dir / "config.json").read_text()))
    cfg = OmegaConf.merge(trained, defaults)
    vocabs = str(ckpt.checkpoint_dir / "vocabs")
    cfg.model.data_config.aux_vocab_path = vocabs
    cfg.model.data_config.esm2_mappings_path = vocabs
    if cfg.model.data_config.clip_counts != settings.clip_counts:
        raise ValueError(f"the package clips at {cfg.model.data_config.clip_counts}")
    if cfg.model.inference_config.precision != settings.precision:
        raise ValueError(f"the package runs at {cfg.model.inference_config.precision}")
    cfg.model.inference_config.batch_size = settings.batch_size
    # The command line's default; the checkpoint's config has no such key.
    cfg.model.model_config.compile_block_mask = True
    return cfg


class TfEmbedder:
    """The pretrained model on the GPU and the package's tokenisation."""

    def __init__(self, ckpt: TfCheckpoint, settings: TfEmbedSettings) -> None:
        found = {name: metadata.version(name) for name in settings.versions}
        if found != settings.versions:
            raise ValueError(f"environment has {found}, the config expects {settings.versions}")
        for name, expected in ckpt.sha256.items():
            digest = file_sha256(ckpt.checkpoint_dir / name)
            if digest != expected:
                raise ValueError(f"{name} has SHA-256 {digest}, expected {expected}")
        self.ckpt, self.settings = ckpt, settings
        self.cfg = official_config(ckpt, settings)
        (self.gene_vocab, self.aux_vocab), self._matrix = load_vocabs_and_embeddings(self.cfg)
        used = {a for mapping in settings.assays.values() for a in mapping.values()}
        unknown = sorted(used - set(self.aux_vocab["assay"]))
        if unknown:
            raise ValueError(f"assay labels {unknown} are not in the checkpoint's vocabulary")
        self._model: Any = None

    def key(self, cells: EmbedInput) -> tuple[str, dict[str, Any]]:
        return tf_key(self.ckpt, self.settings, cells)

    def model(self) -> Any:
        """Every weight loaded (`load_state_dict` is strict), eval mode, on the GPU."""
        if self._model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("TranscriptFormer embedding needs a CUDA GPU")
            m = self.cfg.model
            net = Transcriptformer(
                data_config=m.data_config, model_config=m.model_config,
                loss_config=m.loss_config, inference_config=m.inference_config,
                gene_vocab_dict=self.gene_vocab, aux_vocab_dict=self.aux_vocab,
                emb_matrix=self._matrix,
            )  # fmt: skip
            net.eval()
            weights = self.ckpt.checkpoint_dir / "model_weights.pt"
            net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
            self._model = net.to("cuda")
        return self._model

    def columns(self, cells: EmbedInput) -> npt.NDArray[np.int64]:
        """Dataset genes in the model's vocabulary, in dataset order.

        Raises:
            ValueError: if none is, or if an Ensembl ID repeats (as the package does).
        """
        ids = [e.split(".")[0] for e in cells.ensembl_ids]
        keep = [j for j, e in enumerate(ids) if e and e in self.gene_vocab]
        if not keep or len({ids[j] for j in keep}) != len(keep):
            raise ValueError("no gene in the vocabulary, or a repeated Ensembl ID")
        return np.asarray(keep, dtype=np.int64)

    def batch(self, cells: EmbedInput) -> BatchData:
        """The package's model input for a few cells."""
        keep = self.columns(cells)
        names = np.asarray([cells.ensembl_ids[j].split(".")[0] for j in keep])
        x = cells.counts[:, keep].toarray().astype(np.float32)
        empty = np.flatnonzero(x.sum(axis=1) == 0)
        if empty.size:
            raise ValueError(f"cell {cells.barcodes[empty[0]]} has no count in a known gene")
        d, m = self.cfg.model.data_config, self.cfg.model.model_config
        fields = process_batch(
            x, pd.DataFrame({"assay": assay_labels(self.settings, cells)}), names,
            BatchGeneTokenizer(self.gene_vocab), BatchObsTokenizer(self.aux_vocab),
            d.sort_genes, d.randomize_genes, m.seq_len, d.pad_zeros, d.gene_pad_token,
            self.gene_vocab, d.normalize_to_scale, d.clip_counts, self.aux_vocab,
        )  # fmt: skip
        return BatchData(**fields)

    def embed(self, cells: EmbedInput) -> npt.NDArray[np.float32]:
        net = self.model()
        out = []
        size = self.settings.batch_size
        for first in range(0, len(cells.barcodes), size):
            part = cells.rows(range(first, min(first + size, len(cells.barcodes))))
            b = self.batch(part)
            on_gpu = BatchData(
                gene_counts=b.gene_counts.to("cuda"),
                gene_token_indices=b.gene_token_indices.to("cuda"),
                aux_token_indices=b.aux_token_indices.to("cuda"),
            )
            # What Lightning's "16-mixed" predict loop does.
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                out.append(net.inference(on_gpu)["embeddings"].float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def from_config(path: Path, batch_size: int | None = None) -> TfEmbedder:
    params = read_yaml_mapping(path)["params"]
    settings = TfEmbedSettings.model_validate(params["embedding"])
    if batch_size is not None:
        settings = settings.model_copy(update={"batch_size": batch_size})
    return TfEmbedder(TfCheckpoint.model_validate(params["checkpoint"]), settings)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fill the TranscriptFormer embedding cache.")
    parser.add_argument(
        "--model", type=Path, default=Path("configs/models/transcriptformer_knn.yaml")
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="instead of the config's cache")
    args = parser.parse_args(argv)
    embedder = from_config(args.model)
    cache_dir = args.cache_dir or embedder.settings.cache_dir
    cells = EmbedInput.load(args.input)
    print(json.dumps(fill_and_seal(embedder, cells, cache_dir, "transcriptformer"), indent=2))


if __name__ == "__main__":
    main()
