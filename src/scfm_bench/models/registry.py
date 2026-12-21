"""Maps the `kind` field of a model config to a model class."""

from __future__ import annotations

from scfm_bench.config import ModelConfig
from scfm_bench.models.base import CellTypeModel
from scfm_bench.models.frozen.heads import TfKnnModel, TfProbeModel, UceKnnModel, UceProbeModel
from scfm_bench.models.gbm import LightGbmModel
from scfm_bench.models.geneformer.models import GeneformerKnnModel, GeneformerProbeModel
from scfm_bench.models.knn import PcaKnnModel
from scfm_bench.models.lr import LogisticRegressionModel
from scfm_bench.models.majority import MajorityClassModel
from scfm_bench.models.mlp import MlpModel
from scfm_bench.models.scgpt.models import ScGptFineTuneModel, ScGptKnnModel, ScGptProbeModel
from scfm_bench.models.scvi_lr import ScviLrModel

MODEL_KINDS: dict[str, type[CellTypeModel]] = {
    "majority": MajorityClassModel,
    "lr": LogisticRegressionModel,
    "pca_knn": PcaKnnModel,
    "mlp": MlpModel,
    "lightgbm": LightGbmModel,
    "scvi_lr": ScviLrModel,
    "scgpt_knn": ScGptKnnModel,
    "scgpt_probe": ScGptProbeModel,
    "scgpt_finetune": ScGptFineTuneModel,
    "geneformer_knn": GeneformerKnnModel,
    "geneformer_probe": GeneformerProbeModel,
    "uce_knn": UceKnnModel,
    "uce_probe": UceProbeModel,
    "transcriptformer_knn": TfKnnModel,
    "transcriptformer_probe": TfProbeModel,
}


def model_class(cfg: ModelConfig) -> type[CellTypeModel]:
    """The class registered for `cfg.kind`.

    Raises:
        ValueError: if `cfg.kind` is not registered.
    """
    if cfg.kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {cfg.kind!r}; expected one of {sorted(MODEL_KINDS)}")
    return MODEL_KINDS[cfg.kind]


def build_model(cfg: ModelConfig, seed: int) -> CellTypeModel:
    """Instantiate the model named by `cfg.kind`.

    Raises:
        ValueError: if `cfg.kind` is not registered or its parameters are invalid.
    """
    return model_class(cfg)(cfg.params, seed)
