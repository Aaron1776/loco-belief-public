#!/usr/bin/env bash
# Build the pinned environment (env/environment-alpine.yml, option A, D24) on an acompile node, as a
# batch job (the SSH master can drop mid-step, D24), from the repo on a login node:
#   sbatch --account=ucb-general --time=00:30:00 scripts/pin_alpine/acompile.sbatch scripts/pin_alpine/build_env.sh dry-run
#   sbatch --account=ucb-general --time=03:00:00 scripts/pin_alpine/acompile.sbatch scripts/pin_alpine/build_env.sh create
# dry-run solves only and installs nothing; create installs, then writes the locks.
# Logs go to results/pin_alpine/env_build/ (committed).
set -eo pipefail  # no -u: see env.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/pin_alpine/env.sh
LOG=results/pin_alpine/env_build
mkdir -p "$LOG"
{ echo "# $(date -Is) host $(hostname) module $MINIFORGE_MODULE"; conda --version; mamba --version 2>/dev/null || true
  conda config --show channels channel_priority solver pkgs_dirs envs_dirs; } > "$LOG/conda_info.txt" 2>&1

case "${1:-}" in
dry-run)
    # --dry-run: solve and print the full package list without downloading or installing
    conda env create --dry-run -f env/environment-alpine.yml -p "$PIN_ENV_PREFIX" > "$LOG/dry_run.txt" 2>&1 \
        && echo "dry run solved: $LOG/dry_run.txt" || { echo "dry run FAILED: $LOG/dry_run.txt"; exit 1; }
    ;;
create)
    du -sh "/projects/$USER" > "$LOG/disk_before.txt" 2>&1 || true
    # -f env file; -p explicit prefix under /projects. pip runs inside with PIP_NO_CACHE_DIR=1 (env.sh).
    conda env create -f env/environment-alpine.yml -p "$PIN_ENV_PREFIX" 2>&1 | tee "$LOG/create.txt"
    conda activate "$PIN_ENV_PREFIX"
    # which pysdd file pip installed (wheel expected): pip's own metadata of the installed dist
    python -I -c "import importlib.metadata as m; d=m.distribution('pysdd'); print(d.version, d.read_text('WHEEL'))" > "$LOG/pysdd_wheel.txt"
    grep -i -E "pysdd|cython" "$LOG/create.txt" >> "$LOG/pysdd_wheel.txt" || true
    { echo "# conda list --export -p $PIN_ENV_PREFIX ($(date -Is), $MINIFORGE_MODULE)"
      conda list --export -p "$PIN_ENV_PREFIX"
      echo "# pip freeze"
      pip freeze; } > env/lock-alpine-pinned.txt
    conda env export -p "$PIN_ENV_PREFIX" > env/lock-alpine-pinned.export.yml
    { du -sh "$PIN_ENV_PREFIX" "/projects/$USER/.conda_pkgs"; du -sh "/projects/$USER"; } > "$LOG/disk_after.txt" 2>&1 || true
    echo "env created; locks in env/lock-alpine-pinned.txt and env/lock-alpine-pinned.export.yml"
    ;;
*) echo "usage: $0 dry-run|create" >&2; exit 2 ;;
esac
