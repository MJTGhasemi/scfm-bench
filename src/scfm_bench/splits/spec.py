"""Typed configuration of the split build (`configs/splits.yaml`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import Field, ValidationError, model_validator

from scfm_bench.config import ConfigError, Strict, read_yaml_mapping


class Draw(Strict):
    """A seeded draw of whole groups: `fraction` of the groups in each stratum, at least one."""

    fraction: float = Field(gt=0, lt=1)
    # Obs column that is constant within a group (for example disease per donor).
    stratify_col: str | None = None
    seed: int


class GroupSelector(Strict):
    """Which values of obs column `col` go to a side: named `groups`, or a seeded `draw`."""

    col: str = Field(min_length=1)
    groups: list[str] | None = Field(default=None, min_length=1)
    draw: Draw | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> GroupSelector:
        if (self.groups is None) == (self.draw is None):
            raise ValueError("give exactly one of 'groups' and 'draw'")
        if self.groups is not None and len(set(self.groups)) != len(self.groups):
            raise ValueError(f"groups must be unique, found {self.groups}")
        return self


class OodSpec(Strict):
    """An out-of-distribution split: whole groups held out for test, then for validation.

    Validation groups are chosen among the cells left after the test groups are removed.
    Everything else is train.
    """

    description: str = Field(min_length=1)
    test: GroupSelector
    val: GroupSelector
    # Obs column whose values get their own test column in the tables (D1: technology).
    report_test_by: str | None = None


class IidSpec(Strict):
    """Random split stratified by cell type; train gets what val and test leave."""

    val_fraction: float = Field(gt=0, lt=1)
    test_fraction: float = Field(gt=0, lt=1)
    seed: int

    @model_validator(mode="after")
    def _leaves_train(self) -> IidSpec:
        if self.val_fraction + self.test_fraction >= 1:
            raise ValueError("val_fraction + test_fraction must be below 1")
        return self


class FewShotSpec(Strict):
    """Few-shot training subsets of the OOD train side: k cells per class, per seed."""

    ks: list[int] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _sorted_unique(self) -> FewShotSpec:
        if self.ks != sorted(set(self.ks)) or self.ks[0] < 1:
            raise ValueError(f"ks must be positive, increasing and unique, found {self.ks}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be unique, found {self.seeds}")
        return self


class DatasetSplitSpec(Strict):
    """The splits of one dataset. `alternatives` are reported for comparison, never written."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    ood: OodSpec
    alternatives: dict[str, OodSpec] = Field(default_factory=dict)


class ShiftSplitSpec(Strict):
    """A split with several named test groups (Stage 9), all chosen by one obs column.

    Training, validation and each test group are named values of `col`. Every cell of the
    dataset must fall on exactly one of them, so nothing is left out silently. The files
    go to `<splits_dir>/<directory>/` in the layout of the other splits (the split is
    stored as `ood`, with no iid split), plus `test_groups.csv`.
    """

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    # The processed dataset the split is made on; several splits may share one.
    dataset: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    directory: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+(/[A-Za-z0-9-]+)*$")
    description: str = Field(min_length=1)
    col: str = Field(min_length=1)
    train: list[str] = Field(min_length=1)
    val: list[str] = Field(min_length=1)
    # Test group name -> values of `col`.
    test: dict[str, list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_side_per_value(self) -> ShiftSplitSpec:
        sides = {"train": self.train, "val": self.val}
        sides.update({f"test group {name!r}": values for name, values in self.test.items()})
        seen: dict[str, str] = {}
        for side, values in sides.items():
            if not values:
                raise ValueError(f"{side} names no value of {self.col!r}")
            for value in values:
                if value in seen:
                    raise ValueError(f"{value!r} is given to both {seen[value]} and {side}")
                seen[value] = side
        return self


class SplitsConfig(Strict):
    """The whole split build."""

    processed_dir: Path
    manifest_path: Path
    splits_dir: Path
    docs_path: Path
    iid: IidSpec
    fewshot: FewShotSpec
    # A cell type needs this many training cells in a split to be in that split's label
    # set; otherwise it is removed from train, val and test (docs/DECISIONS.md).
    min_train_cells_per_class: int = Field(gt=0)
    # Classes with fewer test cells than this are listed in the report.
    small_test_class: int = Field(gt=0)
    datasets: list[DatasetSplitSpec] = Field(min_length=1)
    # Stage 9: splits with several test groups, built after the ones above.
    shift_splits: list[ShiftSplitSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> SplitsConfig:
        names = [dataset.name for dataset in self.datasets]
        names += [split.name for split in self.shift_splits]
        if len(set(names)) != len(names):
            raise ValueError(f"dataset and split names must be unique, found {names}")
        directories = [split.directory for split in self.shift_splits]
        directories += [dataset.name for dataset in self.datasets]
        if len(set(directories)) != len(directories):
            raise ValueError(f"split directories must be unique, found {directories}")
        return self

    def shift_spec_sha256(self, name: str) -> str:
        """Hash of everything that determines the files of shift split `name`.

        Raises:
            ConfigError: if no shift split has that name.
        """
        for split in self.shift_splits:
            if split.name == name:
                payload = {
                    "split": split.model_dump(mode="json", exclude={"description", "directory"}),
                    "fewshot": self.fewshot.model_dump(mode="json"),
                    "min_train_cells_per_class": self.min_train_cells_per_class,
                }
                canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
                return hashlib.sha256(canonical.encode()).hexdigest()
        raise ConfigError(f"unknown shift split {name!r} in the splits config")

    def spec_sha256(self, name: str) -> str:
        """Hash of everything that determines the split files of dataset `name`.

        Alternatives and report settings are excluded: they do not change the files.

        Raises:
            ConfigError: if no dataset has that name.
        """
        for dataset in self.datasets:
            if dataset.name == name:
                payload = {
                    "ood": dataset.ood.model_dump(mode="json", exclude={"description"}),
                    "iid": self.iid.model_dump(mode="json"),
                    "fewshot": self.fewshot.model_dump(mode="json"),
                    "min_train_cells_per_class": self.min_train_cells_per_class,
                }
                canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
                return hashlib.sha256(canonical.encode()).hexdigest()
        raise ConfigError(f"unknown dataset {name!r} in the splits config")


def load_splits_config(path: Path) -> SplitsConfig:
    """Load and validate the splits config.

    Raises:
        ConfigError: if the file is missing, is not a YAML mapping, or fails validation.
    """
    try:
        return SplitsConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc
