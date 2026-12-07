#!/usr/bin/env bash
# P2-eval job chain (V10, V8 sampling variance, V9), run on the Spark host inside tmux (D18).
#
# Runs the queued jobs below with at most MAX_CONC concurrent GPU processes (default 3, D18).
# Every 60 s it appends a memory sample (free -g, nvidia-smi) to the monitor log. If used memory
# passes MEM_LIMIT_GB (default 108), the concurrency limit drops to 2 for jobs not yet started
# and the chain log says so. If any job exits non-zero, no further jobs are started (running jobs
# are left to finish) and the chain log records the failure; the job's own run.txt holds the
# verbatim error.
#
# Usage (from the clone root on the Spark):  scripts/v10/run_chain.sh
# Env: MAX_CONC, MEM_LIMIT_GB, DRY_RUN=1 (print the job commands and exit), TEST_JOBS=1 (see below).
# Takeover of a running chain (used once, D18): SKIP="name1 name2" drops jobs from the queue;
# ADOPT="name:dir:start_epoch ..." counts already-running jobs (started by another instance)
# toward the concurrency limit until their run.txt has an exit= line; KILL_AFTER_ADOPTED=<pid>
# sends SIGKILL to the paused old scheduler once every adopted job has ended.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
MAX_CONC="${MAX_CONC:-3}"
MEM_LIMIT_GB="${MEM_LIMIT_GB:-108}"
CHAIN_LOG="results/v10/chain_log.txt"
MON_LOG="results/v10/chain_memory.txt"
mkdir -p results/v10 results/v8 results/v9

# docker exec: host UID (D6), repo root as working dir, no Hub network, tqdm updates every 30 s
EXEC="docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e TQDM_MININTERVAL=30 loco /workspace/scripts/upstream_env.sh python"
DRV="/workspace/scripts/v10/run_released_eval.py"
FP32="--config configs/v10/eval_llama2_7b_zeroshot.json"
Q4="--config configs/v10/eval_llama2_7b_zeroshot_4bit.json"
SHIM="--gen-pad-from-tokenizer"

# name|output dir|command (stdout and stderr of the job go to <dir>/run.txt, except V9)
JOBS=(
  "v10_fp32_f0|results/v10/fp32_f0_s1337|$EXEC $DRV $FP32 $SHIM --formats 0 --check V10 --out-dir results/v10/fp32_f0_s1337"
  "v10_fp32_f1|results/v10/fp32_f1_s1337|$EXEC $DRV $FP32 $SHIM --formats 1 --check V10 --out-dir results/v10/fp32_f1_s1337"
  "v10_fp32_f2|results/v10/fp32_f2_s1337|$EXEC $DRV $FP32 $SHIM --formats 2 --check V10 --out-dir results/v10/fp32_f2_s1337"
  "v10_fp32_f3|results/v10/fp32_f3_s1337|$EXEC $DRV $FP32 $SHIM --formats 3 --check V10 --out-dir results/v10/fp32_f3_s1337"
  "v8_fp32_f0_s1338|results/v8/fp32_f0_s1338|$EXEC $DRV $FP32 $SHIM --formats 0 --torch-seed 1338 --check V8 --out-dir results/v8/fp32_f0_s1338"
  "v8_fp32_f0_s1339|results/v8/fp32_f0_s1339|$EXEC $DRV $FP32 $SHIM --formats 0 --torch-seed 1339 --check V8 --out-dir results/v8/fp32_f0_s1339"
  "v8_fp32_f0_cal_s1337_rerun|results/v8/fp32_f0_cal_s1337_rerun|$EXEC $DRV $FP32 $SHIM --formats 0 --splits calibration --check V8-determinism --out-dir results/v8/fp32_f0_cal_s1337_rerun"
  "v10_4bit_f0|results/v10/4bit_f0_s1337|$EXEC $DRV $Q4 $SHIM --formats 0 --check V10-4bit --out-dir results/v10/4bit_f0_s1337"
  "v9_eb_base|results/v9|$EXEC /workspace/scripts/v9/run_eval_entailmentbank_base.py $SHIM"
)

# TEST_JOBS=1: replace the jobs with short sleeps (one failing) under results/v10/chain_test to
# exercise the scheduler; logs go to results/v10/chain_test/ instead.
if [ "${TEST_JOBS:-0}" = "1" ]; then
  T=results/v10/chain_test
  CHAIN_LOG="$T/chain_log.txt"; MON_LOG="$T/chain_memory.txt"; mkdir -p "$T"
  JOBS=(
    "t1|$T/t1|echo '[v10] runtime settings'; sleep 30"
    "t2|$T/t2|echo '[v10] runtime settings'; sleep 10"
    "t3|$T/t3|echo '[v10] runtime settings'; sleep 20"
    "t4|$T/t4|echo '[v10] runtime settings'; sleep 5; exit 3"
    "t5|$T/t5|echo '[v10] runtime settings'; sleep 5"
  )
fi

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$CHAIN_LOG"; }

if [ "${DRY_RUN:-0}" = "1" ]; then
  for j in "${JOBS[@]}"; do echo "$j"; done
  exit 0
fi

used_gb() { free -g | awk '/^Mem:/ {print $3}'; }

declare -A PID=() START=() DIR=() ADIR=() ASTART=()
QUEUE=()
for j in "${JOBS[@]}"; do
  n="${j%%|*}"
  case " ${SKIP:-} " in *" $n "*) ;; *) QUEUE+=("$j") ;; esac
done
for a in ${ADOPT:-}; do
  IFS=: read -r an ad as <<< "$a"; ADIR[$an]=$ad; ASTART[$an]=$as
done
KILLED_OLD=0
STOP=0
last_mon=0
log "chain start: ${#QUEUE[@]} queued, adopted: ${!ADIR[*]}, skipped: ${SKIP:-none}, MAX_CONC=$MAX_CONC, MEM_LIMIT_GB=$MEM_LIMIT_GB, git $(git rev-parse --short HEAD)"

launch() {
  local spec="$1" name dir cmd
  name="${spec%%|*}"; spec="${spec#*|}"; dir="${spec%%|*}"; cmd="${spec#*|}"
  mkdir -p "$dir"
  if [ "$name" = "v9_eb_base" ]; then
    bash -c "( $cmd ) > $dir/run.txt 2> $dir/stderr.txt; echo exit=\$? >> $dir/run.txt" &
  else
    bash -c "( $cmd ) > $dir/run.txt 2>&1; echo exit=\$? >> $dir/run.txt" &
  fi
  PID[$name]=$!; START[$name]=$(date +%s); DIR[$name]=$dir
  log "start $name (pid ${PID[$name]}, dir $dir, running now $(( ${#PID[@]} )))"
}

while :; do
  now=$(date +%s)
  if (( now - last_mon >= 60 )); then
    u=$(used_gb)
    { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) used_gb=$u running=${!PID[*]} adopted=${!ADIR[*]}"; free -g | head -3; grep -E '^pswp(in|out)' /proc/vmstat | tr '\n' ' '; echo;
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader;
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } >> "$MON_LOG" 2>&1
    if (( u > MEM_LIMIT_GB )) && (( MAX_CONC > 2 )); then
      MAX_CONC=2; log "memory used ${u} GB > ${MEM_LIMIT_GB} GB: concurrency limit dropped to 2 (D18)"
    fi
    last_mon=$now
  fi
  for name in "${!PID[@]}"; do
    if ! kill -0 "${PID[$name]}" 2>/dev/null; then
      wait "${PID[$name]}" 2>/dev/null
      code=$(grep -o '^exit=[0-9]*' "${DIR[$name]}/run.txt" | tail -1 | cut -d= -f2)
      log "end $name exit=${code:-unknown} wall_s=$(( now - START[$name] ))"
      if [ "${code:-1}" != "0" ]; then
        STOP=1; log "job $name failed: no further jobs will start (see ${DIR[$name]}/run.txt)"
        grep -qi 'out of memory\|OutOfMemory' "${DIR[$name]}/run.txt" && log "job $name: out-of-memory error in its log (D18)"
      fi
      unset "PID[$name]"
    fi
  done
  for name in "${!ADIR[@]}"; do
    code=$(grep -o '^exit=[0-9]*' "${ADIR[$name]}/run.txt" 2>/dev/null | tail -1 | cut -d= -f2)
    if [ -n "$code" ]; then
      log "end $name (adopted) exit=$code wall_s=$(( now - ASTART[$name] )) (to within 10 s)"
      if [ "$code" != "0" ]; then
        STOP=1; log "job $name failed: no further jobs will start (see ${ADIR[$name]}/run.txt)"
        grep -qi 'out of memory\|OutOfMemory' "${ADIR[$name]}/run.txt" && log "job $name: out-of-memory error in its log (D18)"
      fi
      unset "ADIR[$name]"
    fi
  done
  if (( ${#ADIR[@]} == 0 )) && [ -n "${KILL_AFTER_ADOPTED:-}" ] && (( KILLED_OLD == 0 )); then
    kill -KILL "$KILL_AFTER_ADOPTED" 2>/dev/null && log "old scheduler pid $KILL_AFTER_ADOPTED killed (all adopted jobs ended)"
    KILLED_OLD=1
  fi
  if (( STOP == 0 )) && (( ${#QUEUE[@]} > 0 )) && (( ${#PID[@]} + ${#ADIR[@]} < MAX_CONC )); then
    spec="${QUEUE[0]}"; launch "$spec"; QUEUE=("${QUEUE[@]:1}")
    # stagger: wait until this job's model is on the GPU (or it exited), at most 300 s
    d="${spec#*|}"; d="${d%%|*}"
    for _ in $(seq 1 60); do
      grep -q -E '^\[v10\] runtime settings|^exit=|Model loaded|trainable params' "$d/run.txt" "$d/stderr.txt" 2>/dev/null && break
      sleep 5
    done
    continue
  fi
  if (( ${#PID[@]} == 0 )) && (( ${#ADIR[@]} == 0 )) && { (( ${#QUEUE[@]} == 0 )) || (( STOP == 1 )); }; then
    break
  fi
  sleep 10
done
log "chain end: stopped=$STOP, not started: ${#QUEUE[@]}"
