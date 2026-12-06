#!/usr/bin/env bash
# Throughput test (docs/DECISIONS.md, "Stage 5 after the pilot gate"): the nine runs of
# configs/probes/throughput_jobs<n>.yaml with --jobs n, for n = 1, 2, 3, one level after the
# other. Writes one JSON line per level to results/throughput/levels.jsonl. Run in tmux.
set -u
cd "$(dirname "$0")/.."
PY=${SCGPT_PY:-/root/venvs/scgpt/bin/python}
mkdir -p results/throughput
for n in 1 2 3; do
  if ! uv run python scripts/spend_guard.py status; then echo "spend stop: not starting level $n"; exit 1; fi
  start=$(date +%s.%N)
  "$PY" -m scfm_bench.grid --config "configs/probes/throughput_jobs$n.yaml" --jobs "$n" \
    > "results/throughput/jobs$n.log" 2>&1
  code=$?
  end=$(date +%s.%N)
  oom=$(grep -c -i "out of memory" "results/throughput/jobs$n.log")
  echo "{\"jobs\": $n, \"start\": $start, \"end\": $end, \"exit_code\": $code, \"oom_lines\": $oom}" \
    >> results/throughput/levels.jsonl
done
