"""Split files on disk: written once, hashed, and read back by the runner.

Per dataset, under `<splits_dir>/<dataset>/`:
  iid.csv, ood.csv   barcode,side          (sorted by barcode)
  fewshot.csv        seed,cell_type,rank,barcode
  splits.json        hashes, held-out groups, removed classes, few-shot shortfalls

A split with several test groups (Stage 9) has the same layout with no iid.csv, and
  test_groups.csv    barcode,test_group    (the test cells of ood.csv, sorted by barcode)
"""

from __future__ import annotations

import hashlib
import io
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from scfm_bench.splits.fewshot import FEWSHOT_COLUMNS, fewshot_barcodes
from scfm_bench.splits.split import Split, SplitError

META_FILE = "splits.json"
FEWSHOT_FILE = "fewshot.csv"
TEST_GROUPS_FILE = "test_groups.csv"
SIDES = ("train", "val", "test")


class SplitRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_sha256: str
    n_train: int
    n_val: int
    n_test: int
    # Cell type -> side -> cells removed because the type has too few training cells.
    removed: dict[str, dict[str, int]]


class OodRecord(SplitRecord):
    test_col: str
    test_groups: list[str]
    val_col: str
    val_groups: list[str]


class FewShotRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_sha256: str
    ks: list[int]
    seeds: list[int]
    # Cell type -> training cells, for classes with fewer than max(ks) training cells.
    # Such a class contributes all of its cells at every k above that number.
    short_classes: dict[str, int]


class GroupedTestRecord(BaseModel):
    """The named test groups of a split with several of them."""

    model_config = ConfigDict(extra="forbid")

    file_sha256: str
    # Test group name -> the values of the split's test column that make it up.
    groups: dict[str, list[str]]
    n_test: dict[str, int]


class SplitMeta(BaseModel):
    """The contents of `splits.json`.

    `iid` is absent, and `processed_dataset` and `test_groups` are present, only for a
    split with several test groups: there `dataset` is the split's name and
    `processed_dataset` the dataset whose cells it divides. Absent fields are left out
    of the file (`meta_json`), so the files of the other splits never change.
    """

    model_config = ConfigDict(extra="forbid")

    dataset: str
    processed_dataset: str | None = None
    data_sha256: str
    spec_sha256: str
    n_cells: int
    min_train_cells_per_class: int
    iid: SplitRecord | None = None
    ood: OodRecord
    test_groups: GroupedTestRecord | None = None
    fewshot: FewShotRecord


def meta_json(meta: SplitMeta) -> str:
    """The text of `splits.json`."""
    return meta.model_dump_json(indent=2, exclude_none=True) + "\n"


def split_csv(split: Split) -> str:
    """The CSV text of a split: `barcode,side`, sorted by barcode."""
    rows = [(b, side) for side in SIDES for b in getattr(split, side)]
    frame = pd.DataFrame(sorted(rows), columns=["barcode", "side"])
    return str(frame.to_csv(index=False, lineterminator="\n"))


def grouped_test_csv(test_groups: Mapping[str, Sequence[str]]) -> str:
    """The CSV text of the test groups: `barcode,test_group`, sorted by barcode."""
    rows = [(barcode, name) for name, barcodes in test_groups.items() for barcode in barcodes]
    frame = pd.DataFrame(sorted(rows), columns=["barcode", "test_group"])
    return str(frame.to_csv(index=False, lineterminator="\n"))


def fewshot_csv(ranks: pd.DataFrame) -> str:
    """The CSV text of the few-shot draws, sorted by seed, cell type and rank."""
    ordered = ranks[list(FEWSHOT_COLUMNS)].sort_values(["seed", "cell_type", "rank"])
    return str(ordered.to_csv(index=False, lineterminator="\n"))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_frozen(directory: Path, files: dict[str, str]) -> bool:
    """Write the split files of one dataset, once.

    Returns:
        True if the files were written, False if identical files already exist.

    Raises:
        SplitError: if the directory exists with different content. Splits are frozen;
            replacing them is a deliberate act (delete the directory after approval).
    """
    if directory.exists():
        existing = {p.name: p.read_text() for p in directory.iterdir() if p.is_file()}
        if existing == files:
            return False
        changed = sorted(n for n in set(existing) | set(files) if existing.get(n) != files.get(n))
        raise SplitError(
            f"{directory} is frozen and the build would change {changed}. Changing a split "
            "needs approval; delete the directory deliberately to rebuild it."
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".tmp-{directory.name}-", dir=directory.parent))
    try:
        tmp.chmod(0o755)  # mkdtemp creates it owner-only
        for name, text in files.items():
            (tmp / name).write_text(text)
        tmp.rename(directory)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def read_meta(directory: Path) -> SplitMeta:
    """Read `splits.json`.

    Raises:
        SplitError: if it is missing or invalid.
    """
    path = directory / META_FILE
    if not path.is_file():
        raise SplitError(f"no split metadata at {path}; run `make splits`")
    try:
        return SplitMeta.model_validate_json(path.read_text())
    except ValidationError as exc:
        raise SplitError(f"{path} is not valid split metadata:\n{exc}") from exc


def _read_verified(directory: Path, name: str, expected_sha256: str) -> pd.DataFrame:
    path = directory / name
    if not path.is_file():
        raise SplitError(f"split file not found: {path}")
    text = path.read_text()
    found = text_sha256(text)
    if found != expected_sha256:
        raise SplitError(
            f"{path} has sha256 {found}, but {META_FILE} records {expected_sha256}; "
            "the file was changed after it was frozen"
        )
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def read_split(directory: Path, name: str) -> Split:
    """Read `iid` or `ood`, verifying the file against the hash in `splits.json`.

    Raises:
        SplitError: if a file is missing, was modified, or holds an unknown side.
    """
    meta = read_meta(directory)
    if name not in ("iid", "ood"):
        raise SplitError(f"unknown split {name!r}; expected 'iid' or 'ood'")
    record: SplitRecord | None = meta.iid if name == "iid" else meta.ood
    if record is None:
        raise SplitError(f"{directory} has no iid split; it provides only 'ood'")
    frame = _read_verified(directory, f"{name}.csv", record.file_sha256)
    unknown = sorted(set(frame["side"]) - set(SIDES))
    if unknown:
        raise SplitError(f"{directory / name}.csv holds unknown sides {unknown}")
    by_side = {side: tuple(frame.loc[frame["side"] == side, "barcode"]) for side in SIDES}
    return Split(name=name, train=by_side["train"], val=by_side["val"], test=by_side["test"])


def read_test_groups(directory: Path) -> dict[str, tuple[str, ...]]:
    """Read the named test groups of a split, verified against `splits.json`.

    Returns:
        Test group name -> its barcodes, sorted; the groups partition the test side.

    Raises:
        SplitError: if the split has no test groups, or the file is missing, was
            modified, or disagrees with the groups and sizes that `splits.json` records.
    """
    record = read_meta(directory).test_groups
    if record is None:
        raise SplitError(f"{directory} has no named test groups")
    frame = _read_verified(directory, TEST_GROUPS_FILE, record.file_sha256)
    groups = {
        str(name): tuple(sorted(rows["barcode"])) for name, rows in frame.groupby("test_group")
    }
    sizes = {name: len(barcodes) for name, barcodes in groups.items()}
    if sizes != record.n_test:
        raise SplitError(
            f"{directory / TEST_GROUPS_FILE} holds groups {sizes}, but {META_FILE} "
            f"records {record.n_test}"
        )
    return groups


def read_fewshot_ranks(directory: Path) -> pd.DataFrame:
    """Read the few-shot draws, verified against `splits.json`."""
    meta = read_meta(directory)
    frame = _read_verified(directory, FEWSHOT_FILE, meta.fewshot.file_sha256)
    return frame.astype({"seed": int, "rank": int})


def read_fewshot_train(directory: Path, k: int, seed: int) -> tuple[str, ...]:
    """Barcodes of the k-shot training subset of the OOD train side for `seed`.

    Raises:
        SplitError: if `k` or `seed` is not one of the frozen draws.
    """
    meta = read_meta(directory)
    if k not in meta.fewshot.ks or seed not in meta.fewshot.seeds:
        raise SplitError(
            f"no few-shot subset for k={k}, seed={seed}; frozen ks are {meta.fewshot.ks} "
            f"and seeds are {meta.fewshot.seeds}"
        )
    return fewshot_barcodes(read_fewshot_ranks(directory), k, seed)
