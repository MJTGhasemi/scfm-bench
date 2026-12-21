#!/bin/sh
# Start sub-stage 9d (scripts/stage9d_pipeline.sh) detached, in the tmux session `stage9d`,
# with its log appended to results/logs/stage9d.log. Run it again after an interruption:
# finished embeddings and complete runs are skipped.
#
# Usage: sh scripts/launch_stage9d.sh      (from the repo root; `make stage9d-launch`)
set -eu

LOG=results/logs/stage9d.log
if [ ! -f configs/stage9d.yaml ]; then
    echo "run this from the repo root" >&2
    exit 1
fi
if tmux has-session -t stage9d 2>/dev/null; then
    echo "the tmux session stage9d already exists; check it with: make stage9d-status" >&2
    exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "the git tree has uncommitted changes; runs from it would not be scored. Commit first." >&2
    exit 1
fi
mkdir -p results/logs
tmux new-session -d -s stage9d "bash scripts/stage9d_pipeline.sh >> $LOG 2>&1"
echo "started in tmux session stage9d; progress: make stage9d-status"
