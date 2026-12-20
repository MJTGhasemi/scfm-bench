#!/bin/sh
# Start the Stage 9 baseline grid (`make stage9-baselines`) so that a closed terminal or an
# idle Mac does not stop it.
#
# Usage: sh scripts/launch_stage9_baselines.sh [JOBS]     (from the repo root; default 1)
#
# - nohup and a background job: the grid survives the terminal that started it.
# - caffeinate -i -m -s: no idle sleep, no disk sleep, and no system sleep while on AC
#   power, for as long as the grid runs. Closing the lid on battery still sleeps the Mac;
#   the grid is then suspended and goes on at wake-up.
# - Output is appended to results/logs/stage9_baselines.log; the process id is in
#   results/logs/stage9_baselines.pid.
# - Resumable: starting it again skips every run whose saved predictions exist and match
#   the hash in their record (scfm_bench.runner.check_resumable) and makes the rest.
set -eu

JOBS="${1:-1}"
LOG_DIR=results/logs
LOG="$LOG_DIR/stage9_baselines.log"
PID_FILE="$LOG_DIR/stage9_baselines.pid"

if [ ! -f configs/experiment_stage9_baselines.yaml ]; then
    echo "run this from the repo root" >&2
    exit 1
fi
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "the grid is already running as process $(cat "$PID_FILE"); log: $LOG" >&2
    exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "the git tree has uncommitted changes; runs from it would not be scored. Commit first." >&2
    exit 1
fi

mkdir -p "$LOG_DIR"
{
    echo "=== launch $(date -u +%Y-%m-%dT%H:%M:%SZ) commit $(git rev-parse HEAD) jobs $JOBS ==="
} >> "$LOG"
nohup caffeinate -i -m -s make stage9-baselines JOBS="$JOBS" >> "$LOG" 2>&1 &
echo $! > "$PID_FILE"
echo "started process $(cat "$PID_FILE"); follow it with: tail -f $LOG"
