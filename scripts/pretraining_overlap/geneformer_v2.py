"""Is any source study of D1, D2 or D3 in Geneformer V2's pretraining corpus (Stage 6)?

Genecorpus-104M lists its 2,903 source datasets in Supplementary Table 1 of Chen, Venkatesh
et al., Nature Computational Science 2026 (10.1038/s43588-026-00972-4), file
43588_2026_972_MOESM3_ESM.xlsx (MD5 2097f9a5d887675d7c1f9bfcfd6017c3), taken from the
open-access copy PMC13215881 through the Europe PMC supplementary-files endpoint.

Run outside the project environments (openpyxl is not a project dependency):

    uv run --with openpyxl python -I scripts/pretraining_overlap/geneformer_v2.py <xlsx>

Prints, per source study, the matching rows (DOI match, case-insensitive), then every row
whose source is not a DOI (a portal URL or similar), which a DOI search cannot rule out.
"""

from __future__ import annotations

import sys

import pandas as pd

# The DOIs checked for scGPT in Stage 5 (q2_search.py), by dataset.
STUDIES = {
    "D1 Baron 2016 (inDrop)": "10.1016/j.cels.2016.08.011",
    "D1 Muraro 2016 (CEL-seq2)": "10.1016/j.cels.2016.09.002",
    "D1 Grun 2016 (CEL-seq)": "10.1016/j.stem.2016.05.010",
    "D1 Lawlor 2017 (Fluidigm C1)": "10.1101/gr.212720.116",
    "D1 Segerstolpe 2016 (Smart-seq2)": "10.1016/j.cmet.2016.08.020",
    "D1 Xin 2016 (dropped from D1)": "10.1016/j.cmet.2016.08.018",
    "D2 Oetjen 2018": "10.1172/jci.insight.124928",
    "D2 Freytag 2018": "10.12688/f1000research.15809.2",
    "D2 Sun 2019": "10.1038/s41467-019-09639-3",
    "D3 Schirmer 2019": "10.1038/s41586-019-1404-z",
}


def main(path: str) -> None:
    table = pd.read_excel(path)
    source = table["source_DOI"].astype(str).str.lower()
    print(f"rows: {len(table)}, cells: {int(table['n_cells_passed_filtering'].sum())}")
    for study, doi in STUDIES.items():
        # F1000 DOIs carry a version suffix; match the stem too.
        stem = doi.lower().rsplit(".", 1)[0] if "f1000" in doi else doi.lower()
        hits = table[source.str.contains(stem, regex=False)]
        print(f"\n{study}  {doi}: {len(hits)} row(s)")
        if len(hits):
            print(hits.to_string(index=False))
    non_doi = table[~source.str.contains("doi.org/10.", regex=False)]
    print(f"\nrows whose source is not a DOI: {len(non_doi)}")
    print(non_doi.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
