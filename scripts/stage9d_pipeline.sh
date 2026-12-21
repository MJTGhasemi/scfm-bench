#!/bin/bash
# Sub-stage 9d on the pod: embeddings, then head runs, then block E. Started by
# scripts/launch_stage9d.sh under tmux; run it again after an interruption to resume.
#
# Two streams run side by side and never share a file they write:
# - the embedding stream fills one cache at a time on the GPU and seals it (a record of the
#   finished file's SHA-256, models/frozen/seal.py);
# - the head stream waits for the seals of a model, checks each cache against its seal, and
#   only then starts that model's head runs, several at a time with two threads each. Head
#   runs are read-only on the cache (SCFM_EMBED_CACHE_READONLY=1).
# Block E (fine-tuned scGPT, exploratory) starts after both streams have finished without
# an error, and only if `stage9d.py gate-e` allows it. Every launch passes `stage9d.py
# gate` first: clean tree, spend under the launch stop, free space on the volume.
# Resumable: cached cells are not embedded again, and the grids skip every run whose saved
# predictions match the hash in its record. Nothing here scores a run or reads a label,
# and nothing stops the pod.
set -uo pipefail

cd "$(dirname "$0")/.."
export UV_CACHE_DIR=/root/.cache/uv PYTHONDONTWRITEBYTECODE=1
MAIN_PY=${MAIN_PY:-/root/venvs/main/bin/python}
SCGPT_PY=${SCGPT_PY:-/root/venvs/scgpt/bin/python}
GENEFORMER_PY=${GENEFORMER_PY:-/root/venvs/geneformer/bin/python}
UCE_PY=${UCE_PY:-/root/venvs/uce/bin/python}
TF_PY=${TF_PY:-/root/venvs/transcriptformer/bin/python}
INPUTS=${EMBED_INPUTS:-/root/embed_inputs}
LOG_DIR=results/logs/stage9d
FAILED=$LOG_DIR/FAILED
DATASETS="d1-pancreas d2-immune d3-ms d4-pbmc"
mkdir -p "$LOG_DIR"

say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

# step <stream> <name> <command...>: gate, run with its own log, stop the stream on failure.
step() {
    local stream=$1 name=$2
    shift 2
    if [ -e "$FAILED" ]; then say "[$stream] not started, a step failed before: $name"; return 1; fi
    if ! "$MAIN_PY" scripts/stage9d.py gate > "$LOG_DIR/gate.last" 2>&1; then
        say "[$stream] GATE STOP before $name: $(tail -n 1 "$LOG_DIR/gate.last")"
        echo "gate before $name" >> "$FAILED"
        return 1
    fi
    say "[$stream] start $name"
    local start=$SECONDS
    if "$@" >> "$LOG_DIR/$name.log" 2>&1; then
        say "[$stream] done $name in $((SECONDS - start)) s"
    else
        say "[$stream] FAILED $name (exit $?), see $LOG_DIR/$name.log"
        echo "$name" >> "$FAILED"
        return 1
    fi
}

embed_stream() {
    local d s
    for d in $DATASETS; do
        [ -f "$INPUTS/$d.npz" ] || step embed "export_$d" "$MAIN_PY" -m scfm_bench.models.frozen.export \
            --dataset "configs/runs/$d.dataset.yaml" --out "$INPUTS/$d.npz" || return 1
    done
    for d in $DATASETS; do
        step embed "embed_transcriptformer_$d" "$TF_PY" -m scfm_bench.models.transcriptformer.embed \
            --input "$INPUTS/$d.npz" || return 1
    done
    # scGPT and Geneformer: the D1 caches are the v1.0 ones (checked complete, then sealed).
    for d in d1-pancreas d4-pbmc; do
        for s in 0 1 2 3 4; do
            step embed "embed_scgpt_${d}_seed$s" "$SCGPT_PY" -m scfm_bench.models.frozen.precompute \
                --model configs/models/scgpt_knn.yaml --dataset "configs/runs/$d.dataset.yaml" --seed "$s" || return 1
        done
    done
    for d in d1-pancreas d4-pbmc; do
        step embed "embed_geneformer_$d" "$GENEFORMER_PY" -m scfm_bench.models.frozen.precompute \
            --model configs/models/geneformer_knn.yaml --dataset "configs/runs/$d.dataset.yaml" || return 1
    done
    for d in $DATASETS; do
        step embed "embed_uce_$d" "$UCE_PY" -m scfm_bench.models.uce.embed --input "$INPUTS/$d.npz" || return 1
    done
    say "[embed] every cache is sealed"
}

# wait_seals <name...>: until every seal exists; gives up if a step has failed.
wait_seals() {
    local n missing
    while :; do
        missing=0
        for n in "$@"; do [ -f "results/cache/sealed/$n.json" ] || missing=1; done
        [ $missing = 0 ] && return 0
        [ -e "$FAILED" ] && return 1
        sleep 30
    done
}

# heads <family> <python> <jobs> <seal names> -- <config:model ...>
heads() {
    local family=$1 py=$2 jobs=$3
    shift 3
    local seals=()
    while [ "$1" != "--" ]; do seals+=("$1"); shift; done
    shift
    wait_seals "${seals[@]}" || { say "[heads] $family: seals missing after a failed step"; return 1; }
    step heads "verify_$family" "$MAIN_PY" -m scfm_bench.models.frozen.seal verify "${seals[@]}" || return 1
    local item
    for item in "$@"; do
        step heads "grid_${item%%:*}_${item##*:}" env SCFM_EMBED_CACHE_READONLY=1 OMP_NUM_THREADS=2 \
            OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
            "$py" -m scfm_bench.grid --config "configs/experiment_stage9_${item%%:*}.yaml" \
            --model "${item##*:}" --jobs "$jobs" || return 1
    done
}

head_stream() {
    local all4="d1-pancreas d2-immune d3-ms d4-pbmc" d s names
    names=(); for d in $all4; do names+=("transcriptformer__$d"); done
    heads transcriptformer "$MAIN_PY" 8 "${names[@]}" -- newmodels_knn:tf-knn newmodels_probe:tf-probe \
        newmodels_v1_knn:tf-knn newmodels_v1_probe:tf-probe || return 1
    names=(); for d in d1-pancreas d4-pbmc; do for s in 0 1 2 3 4; do names+=("scgpt__${d}__seed$s"); done; done
    heads scgpt "$SCGPT_PY" 8 "${names[@]}" -- existing_knn:scgpt-knn existing_probe:scgpt-probe || return 1
    heads geneformer "$GENEFORMER_PY" 8 geneformer__d1-pancreas geneformer__d4-pbmc -- \
        existing_knn:geneformer-knn existing_probe:geneformer-probe || return 1
    names=(); for d in $all4; do names+=("uce__$d"); done
    heads uce "$MAIN_PY" 8 "${names[@]}" -- newmodels_knn:uce-knn newmodels_probe:uce-probe \
        newmodels_v1_knn:uce-knn newmodels_v1_probe:uce-probe || return 1
    say "[heads] blocks B, C and D are complete"
}

say "=== pipeline start, commit $(git rev-parse HEAD) ==="
rm -f "$FAILED"
embed_stream &
embed_pid=$!
head_stream &
head_pid=$!
wait $embed_pid; embed_rc=$?
wait $head_pid; head_rc=$?
if [ $embed_rc != 0 ] || [ $head_rc != 0 ]; then
    say "=== STOPPED before block E: embedding stream exit $embed_rc, head stream exit $head_rc ==="
    exit 1
fi
say "=== confirmatory blocks B, C and D complete (not scored: scoring is sub-stage 9e) ==="
if "$MAIN_PY" scripts/stage9d.py gate-e > "$LOG_DIR/gate_e.log" 2>&1; then
    say "block E allowed: $(head -n 1 "$LOG_DIR/gate_e.log")"
    step blockE grid_scgpt_finetune "$SCGPT_PY" -m scfm_bench.grid \
        --config configs/experiment_stage9_scgpt_finetune.yaml --jobs 1 || { say "=== block E stopped part-way ==="; exit 1; }
    say "=== block E complete ==="
else
    say "=== block E NOT launched: $(tr '\n' ' ' < "$LOG_DIR/gate_e.log") ==="
fi
say "=== pipeline finished; the pod is left running ==="
