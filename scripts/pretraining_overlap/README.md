# Pretraining overlap check (Stage 5)

Is any source study of D1, D2 or D3 in scGPT's pretraining corpus? scGPT pretrained on
CELLxGENE Census 2023-05-08, cells with `disease == 'normal'` and `suspension_type != 'na'`
(scGPT `data/cellxgene/data_config.py`). That build is no longer published; these scripts
query the nearest one, the LTS build 2023-05-15. Run 2026-12-05 with cellxgene-census
1.18.0 and tiledbsoma 2.3.0, outside the project environments:

    uv run --no-project --python 3.11 --with cellxgene-census==1.18.0 python q1_datasets.py

- `q1_datasets.py` writes `datasets_2023-05-15.csv`, the census dataset table (kept here).
- `q2_search.py` searches it by the source studies' DOIs and by keyword.
- `q3_obs.py` counts cells per dataset of pancreas, bone marrow and blood, and any multiple
  sclerosis cells, by disease, assay and suspension type (output: `q3.out`).
- `q4_assays.py` lists every human assay that could be a D1 technology.

The result is in docs/DECISIONS.md (Stage 5, pretraining overlap).
