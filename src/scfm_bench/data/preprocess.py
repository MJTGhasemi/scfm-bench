"""Turn a loaded source dataset into the common AnnData schema.

Order of steps: count policy per group, drop unlabelled cells, drop cells left with no
counts, drop rare cell types, cap the number of cells, map gene identifiers, validate.
Nothing here looks at train or test membership; splits are made later from the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from anndata import AnnData

from scfm_bench.data.counts import CountGroupStats, apply_count_policy
from scfm_bench.data.filters import rare_type_mask, stratified_subsample
from scfm_bench.data.genes import GeneCoverage, gene_coverage, map_genes
from scfm_bench.data.loaders import RawDataset
from scfm_bench.data.schema import BATCH_COL, COUNTS_LAYER, DONOR_COL, LABEL_COL, validate_adata
from scfm_bench.data.spec import DataConfig, DatasetSpec


class PreprocessError(ValueError):
    """Raised when a dataset cannot be brought into the common schema."""


@dataclass(frozen=True)
class PreprocessReport:
    """What the build removed or changed, for the manifest and the data card."""

    n_cells_source: int
    n_genes_source: int
    count_groups: list[CountGroupStats]
    n_cells_dropped_count_policy: int
    n_cells_dropped_unlabelled: int
    n_cells_dropped_zero_counts: int
    dropped_cell_types: dict[str, int]
    n_cells_dropped_subsample: int
    gene_coverage: GeneCoverage


def _clean(column: pd.Series) -> pd.Series:
    return column.astype("string").str.strip()


def preprocess(
    raw: RawDataset, spec: DatasetSpec, config: DataConfig, annotation: pd.DataFrame
) -> tuple[AnnData, PreprocessReport]:
    """Apply the plan's data rules to one dataset.

    Args:
        raw: source values and columns, as loaded.
        spec: column mapping and known normalized groups of this dataset.
        config: shared thresholds (rare cell types, cell cap, seed).
        annotation: gene table from `genes.read_gtf_genes`.

    Returns:
        (schema-valid AnnData with integer counts in `X` and `layers["counts"]`, report).

    Raises:
        PreprocessError: if barcodes or gene IDs repeat, a count group is null, a batch
            value is missing from a non-empty `batch_map`, or no cells survive.
    """
    if not raw.obs.index.is_unique:
        raise PreprocessError(f"{spec.name}: expected unique barcodes, found duplicates")
    if len(set(raw.gene_ids)) != len(raw.gene_ids):
        raise PreprocessError(f"{spec.name}: expected unique gene IDs, found duplicates")
    groups = _clean(raw.obs[spec.count_group_col])
    if groups.isna().any():
        raise PreprocessError(
            f"{spec.name}: {int(groups.isna().sum())} cells have no {spec.count_group_col!r}, "
            "so the count policy cannot be applied to them"
        )

    counts, kept, count_groups = apply_count_policy(
        raw.values,
        groups.to_numpy(dtype=str),
        spec.drop_count_groups,
        config.normalized_total_cv_max,
    )
    obs = raw.obs.loc[kept]
    n_after_policy = len(obs)

    labelled = (
        _clean(obs[spec.label_col]).notna() & _clean(obs[spec.donor_col]).notna()
    ).to_numpy()
    nonzero = np.asarray(counts.sum(axis=1)).ravel() > 0
    keep = labelled & nonzero
    rare_keep, dropped_types = rare_type_mask(
        _clean(obs[spec.label_col])[keep], config.min_cells_per_type
    )
    rows = np.flatnonzero(keep)[rare_keep]
    if rows.size == 0:
        raise PreprocessError(f"{spec.name}: no cells are left after filtering")

    strata = _clean(obs[spec.label_col]).iloc[rows] + "|" + _clean(obs[spec.donor_col]).iloc[rows]
    chosen = rows[stratified_subsample(strata, config.max_cells, config.subsample_seed)]
    counts = counts[chosen]
    obs = obs.iloc[chosen]

    source_batch = _clean(obs[spec.batch_col])
    if spec.batch_map:
        unmapped = sorted(set(source_batch) - set(spec.batch_map))
        if unmapped:
            raise PreprocessError(
                f"{spec.name}: batch values {unmapped} are missing from batch_map"
            )
        source_batch = source_batch.map(spec.batch_map)
    out_obs = pd.DataFrame(
        {
            LABEL_COL: _clean(obs[spec.label_col]).astype(str),
            DONOR_COL: _clean(obs[spec.donor_col]).astype(str),
            BATCH_COL: source_batch.astype(str),
        },
        index=pd.Index(obs.index.astype(str), name="barcode"),
    )
    for out_name, source_name in spec.extra_obs.items():
        out_obs[out_name] = _clean(obs[source_name]).fillna("unknown").astype(str).to_numpy()

    var, n_ambiguous = map_genes(raw.gene_ids, spec.native_gene_id, annotation)
    adata = AnnData(X=counts.copy(), obs=out_obs, var=var, layers={COUNTS_LAYER: counts})
    validate_adata(adata)

    report = PreprocessReport(
        n_cells_source=raw.values.shape[0],
        n_genes_source=raw.values.shape[1],
        count_groups=count_groups,
        n_cells_dropped_count_policy=raw.values.shape[0] - n_after_policy,
        n_cells_dropped_unlabelled=int((~labelled).sum()),
        n_cells_dropped_zero_counts=int((labelled & ~nonzero).sum()),
        dropped_cell_types=dropped_types,
        n_cells_dropped_subsample=int(rows.size - chosen.size),
        gene_coverage=gene_coverage(var, counts, n_ambiguous),
    )
    return adata, report
