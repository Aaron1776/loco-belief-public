# Sourced by every pin-alpine step (build, fetch, smoke, eval jobs). Pins the module and the paths.
#   source scripts/pin_alpine/env.sh            # module purge, miniforge, paths
#   source scripts/pin_alpine/env.sh activate   # the same, then activate the pinned env
# Callers use `set -eo pipefail` without -u: Lmod and conda hooks read unset variables.
# MINIFORGE_MODULE: from `module spider miniforge` on an acompile node, 2026-10-27 (CURC does not update
# modules in place, so the exact version is pinned here). The only miniforge module on Alpine.

MINIFORGE_MODULE="${MINIFORGE_MODULE:-miniforge/24.11.3-0}"
export PIN_REPO="/projects/$USER/loco-belief"
export PIN_ENV_PREFIX="/projects/$USER/software/anaconda/envs/loco_lms_pinned"
export PIN_SCRATCH="/scratch/alpine/$USER/pin_alpine"
export HF_HOME="/projects/$USER/hf_home"       # never /home (2 GB quota)
export PIP_NO_CACHE_DIR=1                       # pip cache would default to /home
export TMPDIR="/scratch/alpine/$USER/tmp"
export LOCO_MACHINE="Alpine aa100"
export LOCO_ENV_LOCK="env/lock-alpine-pinned.txt"
mkdir -p "$TMPDIR" "$PIN_SCRATCH"

type module >/dev/null 2>&1 || source /etc/profile   # Lmod in non-login shells (srun, sbatch)
module purge
module load "$MINIFORGE_MODULE"
eval "$(conda shell.bash hook)"                 # makes `conda activate` work in batch scripts
if [ "${1:-}" = "activate" ]; then
    conda activate "$PIN_ENV_PREFIX"
fi
