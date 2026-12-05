import importlib.metadata as md

import cellxgene_census

print("cellxgene-census", md.version("cellxgene-census"), "tiledbsoma", md.version("tiledbsoma"))
with cellxgene_census.open_soma(census_version="2023-05-15") as census:
    print(census["census_info"]["summary"].read().concat().to_pandas())
    ds = census["census_info"]["datasets"].read().concat().to_pandas()
ds.to_csv("datasets_2023-05-15.csv", index=False)
print(ds.shape, list(ds.columns))
