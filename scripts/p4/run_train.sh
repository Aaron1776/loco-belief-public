#!/usr/bin/env bash
# Phase 4 (4.2): launch one training run with fixes on the Spark host, meant to be run inside tmux.
#
#   scripts/p4/run_train.sh <variant> <fix set> [extra driver flags]
#
# <variant>  implication or all; config configs/repro/train_llama2_7b_<variant>.json (unchanged from
#            Phase 3, seed 1337, five epochs).
# <fix set>  f1   F1 only: --fix-f1 plus the Phase 3 shim S-gen-pad (--gen-pad-from-tokenizer), so
#                 the only difference from the Phase 3 run is F1 (D27); run id ..._F1
#            all  --fix-f1 --fix-f2 --fix-f3 --fix-f4 --fix-f6 --fix-f7; run id ..._F123467
#            none no fix, only the Phase 3 shim S-gen-pad (the released code path); run id without
#                 a fix suffix (the control run of D28)
# SEED (environment, default 1337) is the torch seed: it goes into the run id in place of 1337 and,
# when it is not 1337, to the driver as --torch-seed (run.py L28). The Python seed stays 1337.
# Every run also gets --phase 4, --observe-e1 (E1-pattern count and drawn format per batch in
# train_log.jsonl) and --log-gen-tokens (generated token ids of the validation and test rows); both
# are observers. Extra flags go to the driver, for example --smoke-batches 3.
# RUN_SUFFIX (environment, default empty) is appended to the run id, for example RUN_SUFFIX=_r2 for a
# run that repeats a stopped one without touching its directory.
# Phase 5 options (environment, all off by default; D30). With none set the launcher is the Phase 4
# launcher (tests/test_p5_launchers.py compares the commands with those of the scripts at 6fc794d):
#   PHASE      plan phase (default 4): --phase, the run id prefix and results/p<PHASE>/
#   READOUT    published or renormalized (default unset: no --readout flag, the published readout);
#              goes into the run id in place of "published"
#   LOG_SPACE  1 adds --log-space-wmc (default 0); a renormalized run id ends in _LS with it and in
#              _EPS without it, as the driver's default run id
#   CONFIG     training config (default configs/repro/train_llama2_7b_<variant>.json), for example
#              the learning-rate config configs/p5/train_llama2_7b_implication_lr1p5e-4.json
#   LABEL_MASS P7 (D38, D39): the label-mass weight (default 0: no flag, commands and run ids unchanged);
#              above 0 adds --label-mass-weight <w> and the run id suffix _M<w> after _LS
#   PRINT_ONLY 1 prints the docker command, one argument per line after a "--- command" line, and
#              starts nothing (no directory, no monitor, no run.txt line)
# An interrupt (Ctrl-C, SIGTERM) of this launcher is recorded as exit 130, never as exit 0: the docker
# client returns 0 when it is interrupted while the process in the container keeps running, which is
# how the stopped first all-fixes run got an exit=0 line. Stop the process in the container separately.
#
# Steps, as scripts/p3/run_train.sh: results directory and checkpoints/<run_id>/, a one-minute memory
# monitor (free -g, swap counters, python processes), the driver in the `loco` container
# (docker exec -u 1000:1000: host UID, D6; -w /workspace: repo root; HF_HUB_OFFLINE=1 and
# HF_DATASETS_OFFLINE=1: no Hub access; TQDM_MININTERVAL=30: progress bar at most every 30 s;
# LOCO_CODE_GIT_HASH: the host's commit, for the record) through scripts/upstream_env.sh (D12), stdout
# and stderr to run.txt, then the exit code.
set -uo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 <implication|all> <f1|all|none> [driver flags]" >&2
    exit 2
fi
VARIANT="$1"; FIXSET="$2"; shift 2
case "$VARIANT" in implication|all) ;; *) echo "bad variant: $VARIANT" >&2; exit 2;; esac
case "$FIXSET" in
    f1)  FLAGS=(--fix-f1 --gen-pad-from-tokenizer); SUFFIX="_F1" ;;
    all) FLAGS=(--fix-f1 --fix-f2 --fix-f3 --fix-f4 --fix-f6 --fix-f7); SUFFIX="_F123467" ;;
    none) FLAGS=(--gen-pad-from-tokenizer); SUFFIX="" ;;
    *)   echo "bad fix set: $FIXSET" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
SEED="${SEED:-1337}"
if [ "$SEED" != 1337 ]; then FLAGS+=(--torch-seed "$SEED"); fi
PHASE="${PHASE:-4}"
READOUT="${READOUT:-}"
LOG_SPACE="${LOG_SPACE:-0}"
LABEL_MASS="${LABEL_MASS:-0}"
CONFIG="${CONFIG:-configs/repro/train_llama2_7b_${VARIANT}.json}"
PRINT_ONLY="${PRINT_ONLY:-0}"
RNAME=published
P5SUFFIX=""
case "$READOUT" in
    "") ;;
    published|renormalized) FLAGS+=(--readout "$READOUT"); RNAME="$READOUT" ;;
    *) echo "bad READOUT: $READOUT" >&2; exit 2 ;;
esac
case "$LOG_SPACE" in
    0) ;;
    1) FLAGS+=(--log-space-wmc) ;;
    *) echo "bad LOG_SPACE: $LOG_SPACE" >&2; exit 2 ;;
esac
if [ "$RNAME" = renormalized ]; then
    if [ "$LOG_SPACE" = 1 ]; then P5SUFFIX="_LS"; else P5SUFFIX="_EPS"; fi
fi
case "$LABEL_MASS" in
    0) ;;
    1|2|0.5|0.25) FLAGS+=(--label-mass-weight "$LABEL_MASS"); P5SUFFIX="${P5SUFFIX}_M${LABEL_MASS}" ;;
    *) echo "bad LABEL_MASS: $LABEL_MASS (0, 0.25, 0.5, 1 or 2)" >&2; exit 2 ;;
esac
RUN_ID="${PHASE}_${VARIANT}_${RNAME}_f01_${SEED}${SUFFIX}${P5SUFFIX}${RUN_SUFFIX:-}"
# SMOKE_PREFIX (default smoke_) names a repeated smoke run without overwriting the first, for example smoke_r2_
case " $* " in *" --smoke-batches "*) RUN_ID="${SMOKE_PREFIX:-smoke_}${RUN_ID}" ;; esac
OUT="results/p${PHASE}/$RUN_ID"
GITHASH="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
CMD=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30
    -e LOCO_CODE_GIT_HASH="$GITHASH" loco
    /workspace/scripts/upstream_env.sh python /workspace/scripts/p3/train_released.py
    --config "$CONFIG" --phase "$PHASE" --run-id "$RUN_ID"
    --observe-e1 --log-gen-tokens "${FLAGS[@]}" "$@")
if [ "$PRINT_ONLY" = 1 ]; then
    printf -- '--- command\n'
    printf '%s\n' "${CMD[@]}"
    exit 0
fi
mkdir -p "$OUT" "checkpoints/$RUN_ID"

MON="$OUT/memory.txt"
( while true; do
    { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ)"; free -g | head -2; grep -E '^pswp(in|out)' /proc/vmstat | tr '\n' ' '; echo;
      ps -eo pid,rss,etimes,args --no-headers | awk '$4 ~ /^python/ {printf "proc pid=%s rss_gib=%.2f elapsed_s=%s cmd=%s %s %s %s\n", $1, $2/1048576, $3, $4, $5, $6, $7}'; } >> "$MON" 2>&1
    sleep 60
  done ) &
MON_PID=$!

INTERRUPTED=0
trap 'INTERRUPTED=1' INT TERM
echo "== start $(date -u +%Y-%m-%dT%H:%M:%SZ) host $(hostname) git $GITHASH variant $VARIANT fixes $FIXSET run_id $RUN_ID" >> "$OUT/run.txt"
"${CMD[@]}" >> "$OUT/run.txt" 2>&1
status=$?
if [ "$INTERRUPTED" -eq 1 ] && [ "$status" -eq 0 ]; then status=130; fi
# leading newline: the progress bar may leave the last line of run.txt unterminated
printf '\n== exit=%s %s\n' "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/run.txt"
kill "$MON_PID" 2>/dev/null
exit "$status"
