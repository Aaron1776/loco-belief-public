#!/usr/bin/env bash
# After a pin-alpine job has ended: bring its outputs from /scratch into the repo and commit them.
#   scripts/pin_alpine/collect.sh <RUN_ID> <JOBID> [smoke]
# Login node is fine (copy, gzip, seff, sacct, git only). Commits on the current branch (mod/pin-alpine);
# the Mac fetches it over ssh (remote "alpine", D24).
set -eo pipefail  # no -u: see env.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN_ID="$1"; JOBID="$2"
module load slurmtools
SLURM_OUT=$(ls "/scratch/alpine/$USER/pin_alpine/"slurm-*-"$JOBID".out)
if [ "${3:-}" = "smoke" ]; then
    RES=results/pin_alpine/smoke
    mkdir -p "$RES"
else
    RES="results/pin_alpine/$RUN_ID"
    SRC="/scratch/alpine/$USER/pin_alpine/$RUN_ID"
    [ -L "$RES" ] || { echo "$RES is not the job's symlink; stopping"; exit 1; }
    rm "$RES"
    cp -a "$SRC" "$RES"
fi
cp "$SLURM_OUT" "$RES/"
seff "$JOBID" > "$RES/seff.txt" 2>&1 || true
# -j job; --format fields: allocation, GPUs (AllocTRES), wall, state, exit code, peak host memory
sacct -j "$JOBID" --format=JobID,JobName%20,Partition,QOS,Account%20,AllocTRES%70,Elapsed,State,ExitCode,MaxRSS -P \
    > "$RES/sacct.txt" 2>&1 || true
# gzip files above 500 KB (as V10); scores.json names the log paths before compression
find "$RES" -type f -size +500k ! -name '*.gz' -print -exec gzip -9 {} \;
git add "$RES"
git commit -q -m "Pin-alpine: ${RUN_ID} outputs (job ${JOBID})" -- "$RES"
git log --oneline -1
