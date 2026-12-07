#!/usr/bin/env bash
# Phase 3 (3.2) chain, run on the Spark host inside tmux: optionally wait for a running training
# (its run.txt gets an "== exit=<code>" line from scripts/p3/run_train.sh), then run the listed
# variants one after another with scripts/p3/run_train.sh, one training process at a time. Any
# non-zero exit stops the chain. Progress goes to results/p3/chain_log.txt.
#
#   WAIT_FOR=results/p3/<run_id>/run.txt VARIANTS="all negation" scripts/p3/run_chain.sh
#
# Env: WAIT_FOR (run.txt to wait for; empty = start now), VARIANTS (default "all negation").
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
LOG="results/p3/chain_log.txt"
mkdir -p results/p3
WAIT_FOR="${WAIT_FOR:-}"
VARIANTS="${VARIANTS:-all negation}"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }

if [ -n "$WAIT_FOR" ]; then
    log "waiting for an exit line in $WAIT_FOR"
    until grep -q '^== exit=' "$WAIT_FOR" 2>/dev/null; do sleep 60; done
    st="$(grep '^== exit=' "$WAIT_FOR" | tail -1 | sed 's/^== exit=\([0-9]*\).*/\1/')"
    log "$WAIT_FOR exit=$st"
    if [ "$st" != "0" ]; then log "stopping: the awaited run failed"; exit 1; fi
fi

for v in $VARIANTS; do
    log "start $v at git $(git rev-parse --short HEAD)"
    scripts/p3/run_train.sh "$v"
    st=$?
    log "end $v exit=$st"
    if [ "$st" != "0" ]; then log "stopping the chain after $v"; exit "$st"; fi
done
log "chain done"
