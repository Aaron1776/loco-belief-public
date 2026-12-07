#!/usr/bin/env bash
# P3-pin-spark GPU jobs (D23 track a): the V10 released evaluation in loco-pin, one process at a time.
#
# Runs the named jobs in the order given, each in its own process (seeds torch 1337, Python random
# 1337, as V10). A job's stdout and stderr go to <dir>/run.txt, followed by an "exit=<code>" line. If
# a job exits non-zero, no further job is started. Every 60 s a memory sample (free -g, nvidia-smi
# query) is appended to the monitor log while the chain runs.
#
# Usage (from the worktree root on the Spark, inside tmux):
#   scripts/pin_spark/run_chain.sh probe
#   SHIM= scripts/pin_spark/run_chain.sh fp32_f0 fp32_f1 fp32_f2 fp32_f3 4bit_f0 tf32ctl_f0_cal
# Env: SHIM (default empty = as released; set SHIM=--gen-pad-from-tokenizer only if the probe crashes),
#      DRY_RUN=1 prints the job commands and exits.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT=results/pin_spark
CHAIN_LOG="$OUT/chain_log.txt"
MON_LOG="$OUT/chain_memory.txt"
mkdir -p "$OUT"
SHIM="${SHIM:-}"

# The image has no git: pass the host's commit (with -dirty if src, scripts or tests differ from HEAD)
CODE_HASH="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
# docker exec: host UID (D6), repo root as working dir, no Hub network, tqdm updates every 30 s
EXEC="docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e TQDM_MININTERVAL=30 -e LOCO_CODE_GIT_HASH=$CODE_HASH"
PY="loco-pin /workspace/scripts/upstream_env.sh python /workspace/scripts/v10/run_released_eval.py"
META="--env-lock env/lock-pinned-hf.txt --container-tag loco-belief:pinned-hf --phase pin-spark"
FP32="--config configs/v10/eval_llama2_7b_zeroshot.json"
Q4="--config configs/v10/eval_llama2_7b_zeroshot_4bit.json"
TF32="-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1"

job() {  # name -> "dir|command"
  case "$1" in
    probe)   echo "$OUT/probe_fp32_f0|$EXEC $PY $FP32 $META --formats 0 --splits silver --limit-batches 100 --check PS-probe --out-dir $OUT/probe_fp32_f0" ;;
    fp32_f[0-3]) k="${1#fp32_f}"; echo "$OUT/fp32_f${k}_s1337|$EXEC $PY $FP32 $META $SHIM --formats $k --check PS --out-dir $OUT/fp32_f${k}_s1337" ;;
    4bit_f0) echo "$OUT/4bit_f0_s1337|$EXEC $PY $Q4 $META $SHIM --formats 0 --check PS-4bit --out-dir $OUT/4bit_f0_s1337" ;;
    tf32ctl_f0_cal) echo "$OUT/fp32_f0_cal_tf32_s1337|$EXEC $TF32 $PY $FP32 $META $SHIM --formats 0 --splits calibration --check PS-tf32-control --out-dir $OUT/fp32_f0_cal_tf32_s1337" ;;
    *) echo "unknown job $1" >&2; return 1 ;;
  esac
}

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$CHAIN_LOG"; }

for name in "$@"; do job "$name" >/dev/null || exit 2; done
if [ "${DRY_RUN:-0}" = "1" ]; then
  for name in "$@"; do job "$name"; done
  exit 0
fi

( while true; do
    { echo "== $(date -u +%FT%TZ)"; free -g | sed -n 2p
      nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } >> "$MON_LOG" 2>&1
    sleep 60
  done ) &
MON_PID=$!
trap 'kill $MON_PID 2>/dev/null' EXIT

log "chain start: $* (SHIM='$SHIM', HEAD $(git rev-parse --short HEAD))"
for name in "$@"; do
  spec="$(job "$name")"; dir="${spec%%|*}"; cmd="${spec#*|}"
  mkdir -p "$dir"
  log "start $name: $cmd"
  t0=$(date +%s)
  bash -c "$cmd" > "$dir/run.txt" 2>&1
  code=$?
  echo "exit=$code" >> "$dir/run.txt"
  log "end $name: exit $code, wall $(( $(date +%s) - t0 )) s"
  if [ "$code" -ne 0 ]; then
    log "chain stopped after $name"
    exit "$code"
  fi
done
log "chain done"
