#!/bin/bash -l
# -l: login shell on the compute node, so MODULEPATH includes /curc/sw/alpine-modules (miniforge)
# Batch wrapper for the acompile steps (env create, data and model fetch). A batch job does not depend
# on the owner's SSH master, which can drop while a step runs (D24); srun inside ssh is not used for
# long steps. Arguments are the step's command, run from the repo root; a leading "activate"
# activates the pinned env first. Submit from the repo on a login node, for example:
#   sbatch --account=ucb-general --time=03:00:00 scripts/pin_alpine/acompile.sbatch scripts/pin_alpine/build_env.sh create
#   sbatch --account=ucb-general scripts/pin_alpine/acompile.sbatch scripts/pin_alpine/fetch_data.sh
#   sbatch --account=ucb-general scripts/pin_alpine/acompile.sbatch activate python scripts/pin_alpine/fetch_model.py --out results/pin_alpine/model_check.json
# Resources are acompile's own salloc line (4 cores, 3480M per core, QoS compile, oversubscribe).
#SBATCH --partition=acompile
#SBATCH --qos=compile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3480M
#SBATCH --oversubscribe
#SBATCH --time=02:00:00
#SBATCH --job-name=pin_acompile
#SBATCH --output=/scratch/alpine/%u/pin_alpine/slurm-%x-%j.out
set -eo pipefail  # no -u: see env.sh
cd "/projects/$USER/loco-belief"
echo "# $(date -Is) job $SLURM_JOB_ID account $SLURM_JOB_ACCOUNT host $(hostname) code $(git rev-parse HEAD)"
if [ "${1:-}" = activate ]; then
    shift
    source scripts/pin_alpine/env.sh activate
fi
echo "# step: $*"
status=0
"$@" || status=$?
echo "# $(date -Is) step exit $status"
exit "$status"
