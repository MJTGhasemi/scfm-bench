import re

import pandas as pd

ds = pd.read_csv("datasets_2023-05-15.csv")
dois = [
    "10.1016/j.cels.2016.08.011",
    "10.1016/j.cels.2016.09.002",
    "10.1016/j.stem.2016.05.010",
    "10.1101/gr.212720.116",
    "10.1016/j.cmet.2016.08.020",
    "10.1016/j.cmet.2016.08.018",
    "10.1172/jci.insight.124928",
    "10.12688/f1000research.15809.2",
    "10.1038/s41467-019-09639-3",
    "10.1038/s41586-019-1404-z",
]
print("--- DOI matches")
for d in dois:
    m = ds[
        ds.collection_doi.fillna("").str.lower().str.contains(re.escape(d.lower().split("/")[-1]))
    ]
    print(d, "->", len(m))
    if len(m):
        print(
            m[
                ["dataset_id", "dataset_title", "collection_doi", "dataset_total_cell_count"]
            ].to_string()
        )
kw = (
    r"pancrea|islet|bone marrow|marrow|pbmc|peripheral blood|mononuclear|multiple sclerosis|"
    r"schirmer|baron|muraro|segerstolpe|lawlor|grün|grun|oetjen|freytag|sun |sclerosis|"
    r"cortex|lesion|10x genomics|diabetes|blood"
)
m = ds[
    ds.collection_name.str.contains(kw, case=False) | ds.dataset_title.str.contains(kw, case=False)
]
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
print("--- keyword matches", len(m))
print(
    m[
        [
            "dataset_id",
            "collection_name",
            "dataset_title",
            "collection_doi",
            "dataset_total_cell_count",
        ]
    ]
    .sort_values("collection_name")
    .to_string()
)
