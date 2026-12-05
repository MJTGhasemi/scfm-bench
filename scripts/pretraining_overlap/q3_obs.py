"""Per-dataset human cell counts (obs only) for tissues relevant to D1-D3, census 2023-05-15."""

import cellxgene_census
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
COLS = ["dataset_id", "tissue_general", "assay", "disease", "suspension_type", "donor_id"]
with cellxgene_census.open_soma(census_version="2023-05-15") as census:
    ds = census["census_info"]["datasets"].read().concat().to_pandas().set_index("dataset_id")
    obs = census["census_data"]["homo_sapiens"].obs
    q = "tissue_general in ['pancreas', 'bone marrow', 'blood'] or disease == 'multiple sclerosis'"
    df = obs.read(value_filter=q, column_names=COLS).concat().to_pandas()
    ms_any = (
        obs.read(value_filter="disease == 'multiple sclerosis'", column_names=COLS)
        .concat()
        .to_pandas()
    )
df.to_parquet("obs_relevant.parquet")
df["passes_scgpt_filter"] = (df.suspension_type != "na") & (df.disease == "normal")
g = (
    df.groupby(["tissue_general", "dataset_id"])
    .agg(
        n=("passes_scgpt_filter", "size"),
        n_pass=("passes_scgpt_filter", "sum"),
        assays=("assay", lambda s: ";".join(sorted(s.unique()))),
        diseases=("disease", lambda s: ";".join(sorted(s.unique()))),
        n_donors=("donor_id", "nunique"),
    )
    .reset_index()
)
g["title"] = g.dataset_id.map(ds.dataset_title).str[:55]
g["doi"] = g.dataset_id.map(ds.collection_doi)
print(g.sort_values(["tissue_general", "n_pass"], ascending=[True, False]).to_string(index=False))
print("\nMS cells anywhere in census 2023-05-15:", len(ms_any))
