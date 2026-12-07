#!/usr/bin/env bash
# P3-eval job queue (task 3.3): runs the queued evaluation jobs one at a time, so this module keeps
# exactly one GPU process (D18: two on the machine, the other one is P3-train's) with no idle gap
# between jobs. Modeled on the V10 chain (scripts/v10/run_chain.sh), reduced to a FIFO.
#
# Queue file results/p3/queue.txt, one job per line:
#   <out_dir> v10 <args for scripts/v10/run_released_eval.py, without --out-dir>
#   <out_dir> eb  <args for scripts/p3/run_eval_entailmentbank_ckpt.py>
# Lines starting with # and blank lines are ignored. The first job line is popped (moved to
# results/p3/queue_done.txt with a timestamp) right before it starts, so new lines can be added or
# put first while a job runs. The job's stdout and stderr go to <out_dir>/run.txt (eb: stderr to
# <out_dir>/stderr.txt, as V9), followed by one line "exit=<status>". Events go to
# results/p3/queue_log.txt. On a non-zero exit the queue stops (as the V10 chain did) and leaves
# the remaining lines in place. With an empty queue it waits, polling every 60 s.
#
# Env:  QDIR=<dir>          directory of queue.txt, queue_done.txt and queue_log.txt (default results/p3;
#                           Phase 4 uses QDIR=results/p4 CONTAINER=loco);
#       WAIT_FOR=<run.txt>  wait for an "exit=" line in that file first (a job already running
#                           outside the queue); CONTAINER (default loco-p3eval); DRY=1 prints the
#                           command instead of running it (CPU test).
# Run on the Spark host from the worktree root in tmux:
#   tmux new -d -s p3queue -c <worktree> "WAIT_FOR=results/p3/implication/fp32_f0_s1337/run.txt scripts/p3/run_queue.sh"
set -u
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$W"
QDIR="${QDIR:-results/p3}"
QUEUE="$QDIR/queue.txt"
DONE="$QDIR/queue_done.txt"
LOG="$QDIR/queue_log.txt"
CONTAINER="${CONTAINER:-loco-p3eval}"
mkdir -p "$QDIR"
touch "$QUEUE" "$DONE" "$LOG"

log() { echo "== $(date -u +%FT%TZ) $*" >> "$LOG"; }

pop_job() {
    # prints the first job line and rewrites the queue without it (atomic replace)
    python3 - "$QUEUE" "$DONE" <<'PY'
import sys, os, time
q, d = sys.argv[1], sys.argv[2]
lines = open(q).read().splitlines()
for i, l in enumerate(lines):
    if l.strip() and not l.lstrip().startswith("#"):
        rest = lines[:i] + lines[i + 1:]
        tmp = q + ".tmp"
        open(tmp, "w").write("\n".join(rest) + ("\n" if rest else ""))
        os.replace(tmp, q)
        open(d, "a").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + l + "\n")
        print(l)
        break
PY
}

if [ -n "${WAIT_FOR:-}" ]; then
    log "waiting for exit= in $WAIT_FOR"
    while ! grep -q '^exit=' "$WAIT_FOR" 2>/dev/null; do sleep 60; done
    log "done waiting: $(grep '^exit=' "$WAIT_FOR" | tail -1)"
fi

while true; do
    line="$(pop_job)"
    if [ -z "$line" ]; then
        sleep 60
        continue
    fi
    set -- $line
    out="$1"; kind="$2"; shift 2
    mkdir -p "$out"
    log "start $out ($kind) $*"
    # the container cannot resolve the worktree's .git file; pass the host's hash (see common.git_hash)
    githash="$(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD -- src scripts tests 2>/dev/null || echo -dirty)"
    case "$kind" in
        v10) cmd=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e TQDM_MININTERVAL=30 -e LOCO_CODE_GIT_HASH="$githash" "$CONTAINER" /workspace/scripts/upstream_env.sh python /workspace/scripts/v10/run_released_eval.py "$@" --out-dir "$out") ;;
        eb)  cmd=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e TQDM_MININTERVAL=30 -e LOCO_CODE_GIT_HASH="$githash" "$CONTAINER" /workspace/scripts/upstream_env.sh python /workspace/scripts/p3/run_eval_entailmentbank_ckpt.py "$@") ;;
        *)   log "unknown job kind $kind; stopping"; exit 2 ;;
    esac
    if [ -n "${DRY:-}" ]; then
        echo "DRY: ${cmd[*]} > $out/run.txt"; st=0
    elif [ "$kind" = eb ]; then
        "${cmd[@]}" > "$out/run.txt" 2> "$out/stderr.txt"; st=$?
    else
        "${cmd[@]}" > "$out/run.txt" 2>&1; st=$?
    fi
    echo "exit=$st" >> "$out/run.txt"
    log "end $out exit=$st"
    if [ "$st" -ne 0 ]; then
        log "job failed; queue stopped with $(grep -cv '^\s*#\|^\s*$' "$QUEUE" || true) line(s) left"
        exit 1
    fi
done
