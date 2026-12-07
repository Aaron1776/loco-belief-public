#!/bin/bash -l
# -l: login shell on the compute node, so MODULEPATH includes /curc/sw/alpine-modules (miniforge)
# Smoke test of the pinned env on an A100 MIG test instance. Submit from the repo on a login node:
#   sbatch --account=ucb-general scripts/pin_alpine/smoke.sbatch
# Alpine as of 2026-10-27 has no atesting_a100 partition: the A100 MIG test node (c3gpu-c2-u13) is in
# aa100 under reservation a100_test, and QoS gpu-testing allows one a100_3g.20gb slice for 1 hour.
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --reservation=a100_test
#SBATCH --time=00:20:00
#SBATCH --ntasks=4
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --job-name=pin_smoke
#SBATCH --output=/scratch/alpine/%u/pin_alpine/slurm-%x-%j.out
set -eo pipefail  # no -u: see env.sh
cd "/projects/$USER/loco-belief"
source scripts/pin_alpine/env.sh activate
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi
scripts/upstream_env.sh python "$PWD/scripts/pin_alpine/smoke.py" --out results/pin_alpine/smoke/smoke.json
