"""F1 scGPT in three regimes: R1 frozen embeddings + kNN, R2 linear probe, R3 fine-tuning.

R1 and R2 use scGPT's zero-shot embedding recipe (`scgpt.tasks.embed_data`): every
expressed gene in the vocabulary, up to 1200 tokens, the <cls> embedding, L2-normalised.
R3 follows the annotation tutorial: 3000 highly variable genes chosen on the training
cells, 10 epochs, the model with the lowest validation loss kept. The grids and fixed
settings are in `configs/models/scgpt_*.yaml`; docs/DECISIONS.md (Stage 5) records how each
choice maps to the authors' code.

torch and scgpt are imported inside methods, so this module (and the model registry)
imports in the baseline environment; running these models needs `envs/scgpt`.
"""

from __future__ import annotations

import gc
import logging
import math
import time
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
from anndata import AnnData
from pydantic import Field
from scipy import sparse

from scfm_bench.config import Strict
from scfm_bench.data.schema import COUNTS_LAYER, LABEL_COL
from scfm_bench.models.base import CellTypeModel, FloatArray
from scfm_bench.models.lr import fit_logistic, logistic_diagnostics
from scfm_bench.models.scgpt import genes as gene_map
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache, embedding_key
from scfm_bench.models.scgpt.tokens import TokenSettings, tokenize_cells
from scfm_bench.models.selection import (
    Estimator,
    GridParams,
    GridSearchModel,
    check_class_weight,
    expand_grid,
    macro_f1_on,
    normalized_proba,
)

logger = logging.getLogger(__name__)


class CheckpointParams(Strict):
    """Where the pretrained checkpoint and the gene conversion table are, with their hashes."""

    checkpoint_dir: Path
    checkpoint_sha256: dict[str, str]
    gene_info_path: Path
    gene_info_sha256: str
    use_flash_attn: bool


class EmbedSettings(Strict):
    """scGPT's zero-shot embedding settings (`embed_data` defaults)."""

    max_len: int = Field(gt=1)
    batch_size: int = Field(gt=0)
    n_bins: int = Field(gt=1)
    cache_dir: Path


def _versions() -> dict[str, str]:
    names = ("scgpt", "torch", "flash-attn")
    return {n: metadata.version(n) for n in names}


class _Genes:
    """The checkpoint, the dataset's genes as vocabulary tokens, and collapsed counts."""

    def __init__(self, ckpt_params: CheckpointParams) -> None:
        from scfm_bench.models.scgpt.backbone import file_sha256, load_checkpoint

        self.params = ckpt_params
        self.ckpt = load_checkpoint(ckpt_params.checkpoint_dir, ckpt_params.checkpoint_sha256)
        found = file_sha256(ckpt_params.gene_info_path)
        if found != ckpt_params.gene_info_sha256:
            raise ValueError(
                f"{ckpt_params.gene_info_path} has SHA-256 {found}, "
                f"expected {ckpt_params.gene_info_sha256}"
            )
        self.gene_info = gene_map.read_gene_info(ckpt_params.gene_info_path)
        self.tokens: list[str | None] | None = None

    def collapse(self, adata: AnnData) -> gene_map.CollapsedCounts:
        """Counts per vocabulary token. The token map is fixed by the first call."""
        tokens = gene_map.gene_tokens(adata, self.ckpt.vocab, self.gene_info)
        if self.tokens is None:
            self.tokens = tokens
        elif tokens != self.tokens:
            raise ValueError(
                "cells passed later have a different gene list from the training cells"
            )
        return gene_map.collapse_counts(adata, tokens)

    def ids(self, names: Sequence[str]) -> npt.NDArray[np.int64]:
        return np.asarray([int(self.ckpt.vocab[n]) for n in names], dtype=np.int64)


class _Embedder:
    """Frozen-model embeddings of cells, computed once per key and cached on disk."""

    def __init__(self, ckpt_params: CheckpointParams, settings: EmbedSettings, seed: int) -> None:
        self.genes = _Genes(ckpt_params)
        self.ckpt_params = ckpt_params
        self.settings = settings
        self.seed = seed
        self._model: Any = None
        self.info: dict[str, Any] = {"embed_s": 0.0, "cells_embedded": 0, "cells_from_cache": 0}

    def _meta(self) -> dict[str, Any]:
        s = self.settings
        return {
            "checkpoint_sha256": self.genes.ckpt.sha256,
            "gene_info_sha256": self.ckpt_params.gene_info_sha256,
            "use_flash_attn": self.ckpt_params.use_flash_attn,
            "max_len": s.max_len,
            "batch_size": s.batch_size,
            "n_bins": s.n_bins,
            "seed": self.seed,
            **_versions(),
        }

    def _model_on_gpu(self) -> Any:
        if self._model is None:
            from scfm_bench.models.scgpt.backbone import build_model, cuda_device

            # As embed_data: MVC decoder on, a 1-class head that is never used.
            model = build_model(
                self.genes.ckpt,
                n_cls=1,
                dropout=float(self.genes.ckpt.args["dropout"]),
                do_mvc=True,
                use_flash_attn=self.ckpt_params.use_flash_attn,
                trainable_prefixes=("cls_decoder.",),
            )
            self._model = model.to(cuda_device())
        return self._model

    def embed(self, adata: AnnData) -> FloatArray:
        collapsed = self.genes.collapse(adata)
        meta = self._meta()
        cache = EmbeddingCache(self.settings.cache_dir, embedding_key(meta, collapsed.tokens))
        barcodes = [str(b) for b in adata.obs_names]
        missing = cache.missing(barcodes)
        if missing:
            from scfm_bench.models.scgpt.backbone import cuda_device, embed

            start = time.perf_counter()
            rows = adata.obs_names.get_indexer(missing)
            ckpt = self.genes.ckpt
            settings = TokenSettings(
                cls_id=ckpt.cls_id,
                cls_value=ckpt.pad_value,
                n_bins=self.settings.n_bins,
                max_len=self.settings.max_len,
                sample=True,
            )
            tokens = tokenize_cells(
                sparse.csr_matrix(collapsed.counts[rows]),
                self.genes.ids(collapsed.tokens),
                missing,
                settings,
                self.seed,
            )
            vectors = embed(
                self._model_on_gpu(), ckpt, tokens, self.settings.batch_size, cuda_device()
            )
            cache.add(missing, vectors, meta)
            self.info["embed_s"] += time.perf_counter() - start
            self.info["cells_embedded"] += len(missing)
        self.info["cells_from_cache"] += len(barcodes) - len(missing)
        self.info["cache_dir"] = str(cache.directory)
        self.info["n_genes_in_vocab"] = len(collapsed.tokens)
        return np.asarray(cache.lookup(barcodes), dtype=np.float64)


class ScGptKnnParams(GridParams):
    checkpoint: CheckpointParams
    embedding: EmbedSettings


class ScGptKnnModel(GridSearchModel):
    """R1: kNN (uniform vote, Euclidean on L2-normalised embeddings) on frozen embeddings.

    The authors' reference-mapping tutorial uses 10 neighbours with no tuning. In
    few-shot runs the number of neighbours is at most k, the same fixed rule as B2.
    """

    params_model = ScGptKnnParams
    grid_keys = frozenset({"n_neighbors"})
    regimes: ClassVar[frozenset[str]] = frozenset({"zero_shot_knn"})
    uses_gpu: ClassVar[bool] = True
    settings: ScGptKnnParams

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.embedder = _Embedder(self.settings.checkpoint, self.settings.embedding, self.seed)
        features = self.embedder.embed(train)
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return features

    def _features(self, adata: AnnData) -> FloatArray:
        features = self.embedder.embed(adata)
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return features

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        from sklearn.neighbors import KNeighborsClassifier

        neighbours = min(int(candidate["n_neighbors"]), X.shape[0])
        if self.few_shot_k is not None:
            neighbours = min(neighbours, self.few_shot_k)
        model = KNeighborsClassifier(n_neighbors=neighbours, weights="uniform")
        model.fit(X, list(y))
        return model

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return {"n_neighbors_used": int(estimator.n_neighbors)}


class ScGptProbeParams(GridParams):
    checkpoint: CheckpointParams
    embedding: EmbedSettings
    max_iter_lbfgs: int = Field(gt=0)


class ScGptProbeModel(GridSearchModel):
    """R2: L2 logistic regression on standardised frozen embeddings (mean and SD of train).

    The grid is B1's L2 grid: strength C and class weighting, selected on validation.
    """

    params_model = ScGptProbeParams
    grid_keys = frozenset({"C", "class_weight"})
    regimes: ClassVar[frozenset[str]] = frozenset({"linear_probe"})
    uses_gpu: ClassVar[bool] = True
    settings: ScGptProbeParams

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.embedder = _Embedder(self.settings.checkpoint, self.settings.embedding, self.seed)
        features = self.embedder.embed(train)
        self.mean = features.mean(axis=0)
        std = features.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return self._scale(features)

    def _scale(self, features: FloatArray) -> FloatArray:
        return np.asarray((features - self.mean) / self.std, dtype=np.float64)

    def _features(self, adata: AnnData) -> FloatArray:
        features = self._scale(self.embedder.embed(adata))
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return features

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        return fit_logistic(
            X,
            y,
            l1_ratio=0.0,
            C=float(candidate["C"]),
            max_iter=self.settings.max_iter_lbfgs,
            seed=self.seed,
            class_weight=check_class_weight(candidate["class_weight"]),
        )

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return logistic_diagnostics(estimator)


class FineTuneParams(GridParams):
    """R3 settings. Values come from the annotation tutorial unless the config says otherwise."""

    checkpoint: CheckpointParams
    # None keeps every vocabulary gene: for data that arrives already reduced to selected
    # genes, as the authors' copy of the MS dataset does (the reproduction check).
    n_hvg: int | None = Field(gt=0)
    hvg_flavor: str
    # Few-shot training sets (50 to 1000 cells) use this flavour instead: seurat_v3's loess
    # fit fails on a few dozen cells (docs/DECISIONS.md, Stage 5).
    hvg_flavor_few_shot: str
    n_bins: int = Field(gt=1)
    max_len: int = Field(gt=1)
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    eval_batch_size: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    schedule_ratio: float = Field(gt=0, le=1)
    adam_eps: float = Field(gt=0)
    grad_clip: float = Field(gt=0)
    amp: bool
    # Few-shot runs (no validation labels): a fixed number of optimizer steps, the same at
    # every k; the schedule decays `epochs` times over them, as over the epochs at full data.
    # None trains few-shot runs as full-data runs are trained, `epochs` passes over the
    # training cells with a decay per pass (the scgpt-ft-default variant); the last step
    # is kept, because few-shot runs get no validation labels.
    few_shot_steps: int | None = Field(gt=0)


def balanced_weights(labels: npt.NDArray[np.int64], n_classes: int) -> tuple[float, ...]:
    """scikit-learn's "balanced" weights: cells / (classes x cells of the class).

    Raises:
        ValueError: if a class has no training cell.
    """
    counts = np.bincount(labels, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError("every class needs at least one training cell")
    return tuple(float(len(labels) / (n_classes * c)) for c in counts)


HVG_FLAVORS = ("seurat", "seurat_v3")


def select_hvgs_raw(
    counts: sparse.csr_matrix, names: Sequence[str], n_top: int, flavor: str
) -> list[str]:
    """Top `n_top` highly variable genes of `counts` (cells by `names`), in input gene order.

    "seurat": the baselines' procedure (`models/preprocess.py`): log1p of counts scaled to
    10,000 per cell, then scanpy's "seurat" flavour; it works on a few dozen cells.
    "seurat_v3": scanpy's flavour on raw counts, which scGPT's Preprocessor uses for raw
    data; its loess fit fails on small training sets (docs/DECISIONS.md, Stage 5).
    Genes with no count in these cells are never selected.

    Raises:
        ValueError: on an unknown flavour.
    """
    if flavor not in HVG_FLAVORS:
        raise ValueError(f"hvg_flavor must be one of {HVG_FLAVORS}, found {flavor!r}")
    if flavor == "seurat":
        from scfm_bench.models.preprocess import log_normalize, select_hvgs

        matrix = sparse.csr_matrix(counts, dtype=np.float32)
        holder = AnnData(X=matrix, layers={COUNTS_LAYER: matrix})
        return select_hvgs(log_normalize(holder, 10_000), list(names), n_top)
    import scanpy as sc

    expressed = np.asarray(counts.getnnz(axis=0)).ravel() > 0
    kept = np.asarray(names, dtype=object)[expressed]
    raw = AnnData(X=sparse.csr_matrix(counts[:, expressed], dtype=np.float32))
    table = sc.pp.highly_variable_genes(
        raw, n_top_genes=min(n_top, raw.n_vars), flavor=flavor, inplace=False
    )
    if table is None:
        raise RuntimeError("scanpy returned no highly-variable-gene table")
    return [str(g) for g in kept[table["highly_variable"].to_numpy(dtype=bool)]]


class ScGptFineTuneModel(CellTypeModel):
    """R3: fine-tune every weight of scGPT with the classification loss (tutorial recipe).

    Full data: each grid candidate (learning rate x class weighting) trains for `epochs`;
    within a candidate the epoch with the lowest validation loss is kept (the tutorial's
    rule), and candidates are compared on validation macro-F1 (this benchmark's rule).
    Few-shot: one candidate from the full-data run, `few_shot_steps` steps (or, when that
    is None, `epochs` passes over the training cells), last step kept.
    """

    regimes: ClassVar[frozenset[str]] = frozenset({"fine_tune"})
    uses_gpu: ClassVar[bool] = True

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        super().__init__(params, seed)
        self.settings = FineTuneParams.model_validate(dict(params))
        if set(self.settings.grid) != {"lr", "class_weight"}:
            raise ValueError(
                f"grid must name lr and class_weight, found {sorted(self.settings.grid)}"
            )
        self.candidates = expand_grid(self.settings.grid)
        for candidate in self.candidates:
            check_class_weight(candidate["class_weight"])
        self._model: Any = None

    def _tokens(self, adata: AnnData) -> list[tuple[Any, Any]]:
        collapsed = self.genes.collapse(adata)
        position = {g: j for j, g in enumerate(collapsed.tokens)}
        columns = [position[g] for g in self.hvgs]
        ckpt = self.genes.ckpt
        settings = TokenSettings(
            cls_id=ckpt.cls_id,
            cls_value=0.0,
            n_bins=self.settings.n_bins,
            max_len=self.settings.max_len,
            sample=False,
        )
        return tokenize_cells(
            sparse.csr_matrix(collapsed.counts[:, columns]),
            self.genes.ids(self.hvgs),
            [str(b) for b in adata.obs_names],
            settings,
            self.seed,
        )

    def _schedule(self, n_train: int, few_shot: bool) -> tuple[int, int]:
        """(total steps, steps between learning-rate decays)."""
        s = self.settings
        if few_shot and s.few_shot_steps is not None:
            return s.few_shot_steps, max(1, math.ceil(s.few_shot_steps / s.epochs))
        per_epoch = math.ceil(n_train / s.batch_size)
        return s.epochs * per_epoch, per_epoch

    def fit(
        self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
    ) -> None:
        """Select genes on `train`, then fine-tune every candidate and keep the best.

        Raises:
            ValueError: if `unlabelled` is given, if several candidates have no validation
                set, or if a full-data run has no validation set.
        """
        import torch

        from scfm_bench.models.scgpt.backbone import (
            FineTuneSettings,
            build_model,
            cuda_device,
            fine_tune,
            predict_logits,
        )

        if unlabelled is not None:
            raise ValueError("scGPT fine-tuning trains on labelled cells only")
        few_shot = self.few_shot_k is not None
        if not few_shot and val is None:
            raise ValueError("a full-data fine-tuning run needs a validation set")
        if len(self.candidates) > 1 and val is None:
            raise ValueError(f"{len(self.candidates)} candidates need a validation set")
        device = cuda_device()
        s = self.settings
        self.genes = _Genes(s.checkpoint)
        collapsed = self.genes.collapse(train)
        self.hvgs = (
            list(collapsed.tokens)
            if s.n_hvg is None
            else select_hvgs_raw(
                collapsed.counts,
                collapsed.tokens,
                s.n_hvg,
                s.hvg_flavor_few_shot if few_shot else s.hvg_flavor,
            )
        )
        self.classes_ = sorted(train.obs[LABEL_COL].astype(str).unique())
        index = {c: i for i, c in enumerate(self.classes_)}
        y = np.asarray([index[c] for c in train.obs[LABEL_COL].astype(str)], dtype=np.int64)
        train_tokens = self._tokens(train)
        val_data = None
        if val is not None:
            known = val.obs[LABEL_COL].astype(str)
            if not set(known) <= set(self.classes_):
                raise ValueError("validation has classes that training lacks")
            y_val = np.asarray([index[c] for c in known], dtype=np.int64)
            val_data = (self._tokens(val), y_val)
        total, decay_every = self._schedule(len(train_tokens), few_shot)

        best_score, best_state, best = -1.0, None, self.candidates[0]
        self.selection_ = []
        for candidate in self.candidates:
            start = time.perf_counter()
            model = build_model(
                self.genes.ckpt,
                n_cls=len(self.classes_),
                dropout=s.dropout,
                do_mvc=False,
                use_flash_attn=s.checkpoint.use_flash_attn,
                trainable_prefixes=("cls_decoder.",),
            )
            weights = (
                balanced_weights(y, len(self.classes_))
                if candidate["class_weight"] == "balanced"
                else None
            )
            settings = FineTuneSettings(
                lr=float(candidate["lr"]),
                batch_size=s.batch_size,
                total_steps=total,
                decay_every=decay_every,
                schedule_ratio=s.schedule_ratio,
                adam_eps=s.adam_eps,
                grad_clip=s.grad_clip,
                amp=s.amp,
                eval_batch_size=s.eval_batch_size,
                seed=self.seed,
                class_weights=weights,
            )
            result = fine_tune(model, self.genes.ckpt, train_tokens, y, settings, device, val_data)
            entry: dict[str, Any] = {
                "params": dict(candidate),
                "best_epoch": result.best_epoch,
                "history": result.history,
            }
            if val_data is not None and len(self.candidates) > 1:
                model.load_state_dict(result.state_dict)
                logits = predict_logits(
                    model, self.genes.ckpt, val_data[0], s.eval_batch_size, device, s.amp
                )
                predicted = [self.classes_[j] for j in logits.argmax(axis=1)]
                score = macro_f1_on([self.classes_[j] for j in val_data[1]], predicted)
                entry["val_macro_f1"] = score
                logger.info("scGPT fine-tune %s: val macro-F1 %.4f", candidate, score)
            else:
                score = 0.0
            entry["seconds"] = time.perf_counter() - start
            self.selection_.append(entry)
            if score > best_score:
                best_score, best, best_state = score, candidate, result.state_dict
            del model
            gc.collect()
            torch.cuda.empty_cache()

        assert best_state is not None
        self._model = build_model(
            self.genes.ckpt,
            n_cls=len(self.classes_),
            dropout=s.dropout,
            do_mvc=False,
            use_flash_attn=s.checkpoint.use_flash_attn,
            trainable_prefixes=("cls_decoder.",),
        )
        self._model.load_state_dict(best_state)
        self._model.to(device)
        self.selected_params_ = dict(best)
        from scgpt.model import flash_attn_compat

        self.fit_info_ = {
            "n_genes_in_vocab": len(collapsed.tokens),
            "n_hvg": len(self.hvgs),
            "total_steps": total,
            "decay_every": decay_every,
            "few_shot_fixed_steps": few_shot and s.few_shot_steps is not None,
            "flash_attn_backend": flash_attn_compat.flash_attn_backend,
            **_versions(),
        }

    def predict_proba(self, adata: AnnData) -> FloatArray:
        """Softmax of the classifier logits.

        Raises:
            RuntimeError: if called before `fit`.
        """
        from scfm_bench.models.scgpt.backbone import cuda_device, predict_logits

        if self._model is None:
            raise RuntimeError("ScGptFineTuneModel.predict_proba called before fit")
        logits = predict_logits(
            self._model,
            self.genes.ckpt,
            self._tokens(adata),
            self.settings.eval_batch_size,
            cuda_device(),
            self.settings.amp,
        ).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        proba = np.exp(logits)
        return normalized_proba(proba)
