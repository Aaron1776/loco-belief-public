#!/usr/bin/env bash
# Phase 5 (5.1; D30): write the docker commands that the Phase 4 launchers of a given commit issue for
# every Phase 4 setting, as the expectation of tests/test_p5_launchers.py. Nothing is started.
#
#   scripts/p5/launcher_expectations.sh <commit> <output file>
#   (committed expectation: scripts/p5/launcher_expectations.sh 6fc794d tests/expectations/p4_launcher_commands.txt)
#
# The two scripts of <commit> (scripts/p4/run_train.sh, scripts/p4/run_eval_set.sh) are exported with
# `git archive` (no checkout, no worktree) into a temporary directory and run there with two stubs
# first on PATH: `docker` writes "--- command", "docker" and then each of its arguments on its own line
# to the capture file and exits 0; `git` prints a fixed 40-character hash for rev-parse and exits 0
# for everything else, so the hash in LOCO_CODE_GIT_HASH is the same in the expectation and in the
# test. run_eval_set.sh needs the training run's "== exit=0" line, which is written into the temporary
# copy. One argument per line keeps the file independent of the bash version (no %q quoting).
# Settings (one block each, headed "=== <script> <arguments> [environment]"):
#   run_train.sh: implication f1; implication all; all all; implication none with SEED=1338;
#                 implication all with RUN_SUFFIX=_r2; implication all --smoke-batches 3
#   run_eval_set.sh: implication_F1; implication_F1 f23; implication_F123467_r2; all_F123467;
#                 implication_ctrl1338
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: $0 <commit> <output file>" >&2; exit 2; fi
REV="$1"; OUTFILE="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d)"  # this script's own temporary directory, removed on exit
trap 'rm -r "$TMP"' EXIT
mkdir -p "$TMP/repo" "$TMP/bin"
git -C "$ROOT" archive "$REV" scripts/p4/run_train.sh scripts/p4/run_eval_set.sh | tar -x -C "$TMP/repo"
cat > "$TMP/bin/docker" <<'EOS'
#!/usr/bin/env bash
{ printf -- '--- command\n'; printf '%s\n' docker "$@"; } >> "$CAPTURE"
exit 0
EOS
cat > "$TMP/bin/git" <<'EOS'
#!/usr/bin/env bash
if [ "${1:-}" = rev-parse ]; then echo 0123456789abcdef0123456789abcdef01234567; fi
exit 0
EOS
chmod +x "$TMP/bin/docker" "$TMP/bin/git"
for r in 4_implication_published_f01_1337_F1 4_implication_published_f01_1337_F123467_r2 4_all_published_f01_1337_F123467 4_implication_published_f01_1338; do
    mkdir -p "$TMP/repo/results/p4/$r"
    echo "== exit=0 2026-11-09T00:00:00Z" > "$TMP/repo/results/p4/$r/run.txt"
done
: > "$TMP/out.txt"
block() {  # block <header> <env assignments...> -- <script> <args...>
    local header="$1"; shift
    local envs=()
    while [ "$1" != -- ]; do envs+=("$1"); shift; done
    shift
    export CAPTURE="$TMP/capture.txt"
    : > "$CAPTURE"
    ( cd "$TMP/repo" && env PATH="$TMP/bin:$PATH" ${envs[@]+"${envs[@]}"} bash "$@" > /dev/null 2>&1 ) || true
    { echo "=== $header"; cat "$CAPTURE"; } >> "$TMP/out.txt"
}
block "run_train.sh implication f1" -- scripts/p4/run_train.sh implication f1
block "run_train.sh implication all" -- scripts/p4/run_train.sh implication all
block "run_train.sh all all" -- scripts/p4/run_train.sh all all
block "run_train.sh implication none SEED=1338" SEED=1338 -- scripts/p4/run_train.sh implication none
block "run_train.sh implication all RUN_SUFFIX=_r2" RUN_SUFFIX=_r2 -- scripts/p4/run_train.sh implication all
block "run_train.sh implication all --smoke-batches 3" -- scripts/p4/run_train.sh implication all --smoke-batches 3
block "run_eval_set.sh implication_F1" -- scripts/p4/run_eval_set.sh implication_F1
block "run_eval_set.sh implication_F1 f23" -- scripts/p4/run_eval_set.sh implication_F1 f23
block "run_eval_set.sh implication_F123467_r2" -- scripts/p4/run_eval_set.sh implication_F123467_r2
block "run_eval_set.sh all_F123467" -- scripts/p4/run_eval_set.sh all_F123467
block "run_eval_set.sh implication_ctrl1338" -- scripts/p4/run_eval_set.sh implication_ctrl1338
mkdir -p "$(dirname "$OUTFILE")"
cp "$TMP/out.txt" "$OUTFILE"
echo "wrote $OUTFILE ($(grep -c '^--- command' "$OUTFILE") commands) from $REV"
