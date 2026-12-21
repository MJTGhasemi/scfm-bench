"""Time probe fits as sub-stage 9d would run them: several processes, two threads each.

Usage: OMP_NUM_THREADS=2 uv run python scripts/stage9_head_timing.py [jobs]

Fits one candidate of the probe grid per task on the v1.0 Geneformer embeddings of a
dataset's OOD training cells, `jobs` tasks at a time. Training labels only: nothing is
predicted or scored. Writes results/smoke_stage9/head_timing.json for the gate forecast.
A task over the time limit is recorded as such with the limit as its time.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scfm_bench.config import read_yaml_mapping

OUT = Path("results/smoke_stage9/head_timing.json")
CONFIG = Path("configs/models/geneformer_probe.yaml")
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
LIMIT_S = 150


def one(dataset: str, index: int) -> None:
    """Fit candidate `index`, printing its seconds (data loading excluded)."""
    import anndata as ad
    import numpy as np

    from scfm_bench.data.schema import LABEL_COL
    from scfm_bench.models.geneformer.models import probe_head
    from scfm_bench.models.selection import expand_grid
    from scfm_bench.splits.files import read_split

    params = read_yaml_mapping(CONFIG)["params"]
    train = list(read_split(Path("data/splits") / dataset, "ood").train)
    obs = ad.read_h5ad(f"data/processed/{dataset}.h5ad", backed="r").obs
    labels = obs.loc[train, LABEL_COL].astype(str).tolist()
    for path in Path(params["embedding"]["cache_dir"]).glob("*/embeddings.npz"):
        with np.load(path) as stored:
            rows = {b: i for i, b in enumerate(stored["barcodes"].tolist())}
            if all(b in rows for b in train):
                x = stored["embeddings"][[rows[b] for b in train]].astype(np.float64)
                break
    else:
        raise SystemExit(f"no cache holds {dataset}")
    std = x.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(std > 0, std, 1.0)
    candidate = expand_grid(params["grid"])[index]
    start = time.perf_counter()
    probe_head(x, labels, candidate, params["max_iter_lbfgs"], 0)
    print(time.perf_counter() - start)


def timed(task: tuple[str, int]) -> dict[str, object]:
    cmd = [sys.executable, __file__, "one", task[0], str(task[1])]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=LIMIT_S)
        seconds, status = float(done.stdout.split()[-1]), "ok"
    except subprocess.TimeoutExpired:
        seconds, status = float(LIMIT_S), "over the limit"
    return {"dataset": task[0], "candidate": task[1], "fit_s": seconds, "status": status}


def main() -> None:
    if sys.argv[1:2] == ["one"]:
        one(sys.argv[2], int(sys.argv[3]))
        return
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tasks = [(d, i) for d in reversed(DATASETS) for i in range(6)]
    start = time.perf_counter()
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(timed, tasks))
    report = {"jobs": jobs, "wall_s": time.perf_counter() - start, "fits": rows}
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
