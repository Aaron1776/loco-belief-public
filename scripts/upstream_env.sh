#!/usr/bin/env bash
# Run a command against the upstream code (third_party/loco-llm) with our data layout.
#
# Upstream hard-codes cwd-relative data paths (for example "data/beliefbank/templates.json"
# in five places in dataset/beliefbank.py). Our raw data lives in data/raw/ (plan section 3),
# and the submodule is read-only, so per D12 this wrapper:
#   1. creates a fresh temporary directory,
#   2. puts a single symlink "data" in it pointing at the data directory,
#   3. puts the upstream repo on PYTHONPATH, exports LOCO_REPO_ROOT, and sets
#      PYTHONDONTWRITEBYTECODE=1 so no bytecode is written into the submodule,
#   4. runs the command with that temporary directory as the working directory,
#   5. removes the temporary directory and returns the command's exit code.
#
# Usage:   scripts/upstream_env.sh <command> [args...]
# Example: scripts/upstream_env.sh python scripts/verify/v1_dataset_stats.py
# Env:     LOCO_DATA_DIR  data directory to expose as "data/" (default: <repo>/data/raw)
#
# The command runs inside the temporary directory, so give script paths as absolute
# paths (for example /workspace/scripts/verify/v1_dataset_stats.py inside `loco`), and
# have scripts write outputs by absolute path (use $LOCO_REPO_ROOT).

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: $0 <command> [args...]" >&2
    exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$REPO/third_party/loco-llm"
DATA_DIR="${LOCO_DATA_DIR:-$REPO/data/raw}"
if [ ! -d "$DATA_DIR/beliefbank" ]; then
    echo "upstream_env: $DATA_DIR/beliefbank not found (set LOCO_DATA_DIR)" >&2
    exit 1
fi
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
if [ ! -f "$UPSTREAM/dataset/beliefbank.py" ]; then
    echo "upstream_env: upstream submodule missing at $UPSTREAM" >&2
    exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/upstream_env.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
ln -s "$DATA_DIR" "$TMP/data"

export LOCO_REPO_ROOT="$REPO"
export LOCO_DATA_DIR="$DATA_DIR"
export PYTHONPATH="$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
# Do not write __pycache__ into the read-only submodule (upstream tracks cpython-310 .pyc files;
# Python 3.12 would add untracked cpython-312 files and mark the submodule dirty).
export PYTHONDONTWRITEBYTECODE=1

cd "$TMP"
set +e
"$@"
status=$?
set -e
exit "$status"
