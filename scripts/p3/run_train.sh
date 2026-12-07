#!/usr/bin/env bash
# Phase 3 (3.2): launch one released training run on the Spark host, meant to be run inside tmux.
#
#   scripts/p3/run_train.sh <variant> [extra driver flags]
#
# <variant> is implication, all or negation; the config is configs/repro/train_llama2_7b_<variant>.json
# and the run id 3_<variant>_published_f01_1337 (plan section 12). The script:
#   1. creates results/p3/<run_id>/ and checkpoints/<run_id>/,
#   2. starts a one-minute memory monitor into memory.txt: free -g, vmstat swap counters, and every
#      python process on the host (pid, RSS in GiB, elapsed s, first words of the command), so any
#      concurrent GPU process (D18: training plus one evaluation) is logged explicitly rather than
#      inferred from used memory,
#   3. runs the driver in the `loco` container (docker exec -u 1000:1000: host UID, D6; -w /workspace:
#      repo root; HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1: no network access to the Hub, the model
#      and WikiText-2 are cached (verification 1.3, 1.4); TQDM_MININTERVAL=30: progress-bar refresh
#      at most every 30 s), through scripts/upstream_env.sh (D12), with S-gen-pad on
#      (--gen-pad-from-tokenizer, verification V10), stdout and stderr to run.txt,
#   4. appends the exit code to run.txt and stops the monitor.
set -uo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <implication|all|negation> [driver flags]" >&2
    exit 2
fi
VARIANT="$1"; shift
case "$VARIANT" in implication|all|negation) ;; *) echo "bad variant: $VARIANT" >&2; exit 2;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_ID="3_${VARIANT}_published_f01_1337"
OUT="results/p3/$RUN_ID"
mkdir -p "$OUT" "checkpoints/$RUN_ID"

MON="$OUT/memory.txt"
( while true; do
    { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ)"; free -g | head -2; grep -E '^pswp(in|out)' /proc/vmstat | tr '\n' ' '; echo;
      ps -eo pid,rss,etimes,args --no-headers | awk '$4 ~ /^python/ {printf "proc pid=%s rss_gib=%.2f elapsed_s=%s cmd=%s %s %s %s\n", $1, $2/1048576, $3, $4, $5, $6, $7}'; } >> "$MON" 2>&1
    sleep 60
  done ) &
MON_PID=$!

echo "== start $(date -u +%Y-%m-%dT%H:%M:%SZ) host $(hostname) git $(git rev-parse --short HEAD) variant $VARIANT run_id $RUN_ID" >> "$OUT/run.txt"
docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30 loco \
    /workspace/scripts/upstream_env.sh python /workspace/scripts/p3/train_released.py \
    --config "configs/repro/train_llama2_7b_${VARIANT}.json" --gen-pad-from-tokenizer --run-id "$RUN_ID" "$@" \
    >> "$OUT/run.txt" 2>&1
status=$?
echo "== exit=$status $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/run.txt"
kill "$MON_PID" 2>/dev/null
exit "$status"
