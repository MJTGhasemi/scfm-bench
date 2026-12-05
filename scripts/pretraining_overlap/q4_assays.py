"""Any human cells in census 2023-05-15 from the D1 pancreas assays, in any tissue?"""

import cellxgene_census

with cellxgene_census.open_soma(census_version="2023-05-15") as census:
    obs = census["census_data"]["homo_sapiens"].obs
    assays = sorted(obs.read(column_names=["assay"]).concat().to_pandas().assay.unique())
    print("all human assays:", assays)
    hits = [
        a
        for a in assays
        if any(k in a.lower() for k in ["indrop", "cel-seq", "fluidigm", "c1", "smarter"])
    ]
    print("D1-type assays present:", hits)
    if hits:
        df = (
            obs.read(
                value_filter=f"assay in {hits}",
                column_names=["dataset_id", "assay", "tissue_general", "disease"],
            )
            .concat()
            .to_pandas()
        )
        print(df.groupby(["assay", "tissue_general", "dataset_id", "disease"]).size().to_string())
