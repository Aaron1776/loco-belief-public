#!/usr/bin/env bash
# 6.2: run the axiom survey, the raw RDF/XML counts and the table generator in loco-p6onto.
#
# Run on the Spark host from the root of the P6 worktree, in tmux:
#   scripts/p6/run_survey.sh [doid doid-merged mondo]
# Passes the host's git hash and dirty flag into the container (the worktree's .git file points
# outside the mount, so git cannot answer inside it). PRINT_ONLY=1 prints the commands only.
set -euo pipefail
KEYS=${*:-"doid doid-merged mondo"}
HASH=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')
EXEC="docker exec -u 1000:1000 -w /workspace -e LOCO_CODE_GIT_HASH=$HASH -e LOCO_CODE_DIRTY=$DIRTY loco-p6onto"
run() {
  echo "+ $*"
  if [[ "${PRINT_ONLY:-0}" != "1" ]]; then bash -c "$*"; fi
}
echo "== code $HASH dirty=$DIRTY keys: $KEYS"
for k in $KEYS; do
  run "mkdir -p results/p6/survey/$k"
  run "$EXEC python scripts/p6/survey.py --ontology $k > results/p6/survey/$k/survey_stdout.txt 2>&1"
  run "$EXEC python scripts/p6/rdfxml_counts.py --ontology $k > results/p6/survey/$k/rdfxml_counts_stdout.txt 2>&1"
done
run "$EXEC python scripts/p6/survey_tables.py"
echo "== done"
