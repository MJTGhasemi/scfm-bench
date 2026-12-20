"""Typed configuration of the scoring step (`configs/scoring.yaml`)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, ValidationError

from scfm_bench.config import ConfigError, SplitName, Strict, read_yaml_mapping


class BootstrapConfig(Strict):
    n_resamples: int = Field(gt=0)
    confidence: float = Field(gt=0, lt=1)
    seed: int


class GroupScoreSpec(Strict):
    """Secondary scores per value of an obs column, for one dataset and split.

    Within a group, macro-F1 is averaged over the classes with at least
    `min_test_cells_per_class` test cells in that group.
    """

    dataset: str = Field(min_length=1)
    split: SplitName
    column: str = Field(min_length=1)
    min_test_cells_per_class: int = Field(ge=1)


class ScoringConfig(Strict):
    """Paths are relative to the working directory, which is the repo root."""

    runs_dir: Path
    summary_path: Path
    bootstrap: BootstrapConfig
    ece_bins: int = Field(gt=0)
    # Refuse to score a run whose run.json does not record a clean git tree.
    require_clean_runs: bool
    group_scores: list[GroupScoreSpec] = Field(default_factory=list)
    # Datasets whose split has several named test groups (`test_groups.csv`). Each group
    # of such a run is scored as its own scope; a run of a listed dataset whose split
    # directory holds no test groups is an error.
    test_group_datasets: list[str] = Field(default_factory=list)

    def group_spec(self, dataset: str, split: str) -> GroupScoreSpec | None:
        """The group scoring rule for this dataset and split, if there is one."""
        matches = [g for g in self.group_scores if (g.dataset, g.split) == (dataset, split)]
        if len(matches) > 1:
            raise ConfigError(f"more than one group_scores entry for {dataset} {split}")
        return matches[0] if matches else None


def load_scoring_config(path: Path) -> ScoringConfig:
    """Load and validate the scoring config.

    Raises:
        ConfigError: if the file is missing, is not a YAML mapping, or fails validation.
    """
    try:
        return ScoringConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc
