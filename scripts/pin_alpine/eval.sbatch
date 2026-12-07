#!/bin/bash -l
# -l: login shell on the compute node, so MODULEPATH includes /curc/sw/alpine-modules (miniforge)
# One released-evaluation run (V10 driver, unchanged) on one A100. Submit from the repo on a login node:
#   sbatch --account=ucb-general --time=<HH:MM:SS> \
#     --export=ALL,RUN_ID=<run>,CONFIG=configs/v10/eval_llama2_7b_zeroshot.json,FORMATS="0",SPLITS="calibration silver",EXTRA="" \
#     scripts/pin_alpine/eval.sbatch
# RUN_ID   results/pin_alpine/<RUN_ID>; refuses to run if it already exists (never overwrite)
# CONFIG   eval config, repo-relative (fp32: ..._zeroshot.json, 4-bit: ..._zeroshot_4bit.json)
# FORMATS  prompt formats; SPLITS calibration and/or silver
# EXTRA    extra driver flags: "--limit-batches 100" (probe only), "--gen-pad-from-tokenizer" (S-gen-pad)
# Outputs land in /scratch/alpine/$USER/pin_alpine/<RUN_ID>, reached through the symlink
# results/pin_alpine/<RUN_ID>, so the repo-relative paths in scores.json stay right. After the job,
# scripts/pin_alpine/collect.sh replaces the symlink with a copy, adds seff and sacct, and commits.
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --gres=gpu:a100-40gb:1   # the paper's A100-40GB; fallback a100_80gb (override with --gres, recorded)
#SBATCH --job-name=pin_eval
#SBATCH --output=/scratch/alpine/%u/pin_alpine/slurm-%x-%j.out
set -eo pipefail  # no -u: see env.sh
: "${RUN_ID:?set RUN_ID}" "${CONFIG:?set CONFIG}" "${FORMATS:?set FORMATS}"
SPLITS="${SPLITS:-calibration silver}"
cd "/projects/$USER/loco-belief"
source scripts/pin_alpine/env.sh activate
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TQDM_MININTERVAL=30
# Upstream log_outputs opens its log with open(path, "a") and no encoding, so Python takes the locale's
# encoding, and the batch job's was ASCII (probe 35023450, PA.2). LC_ALL and PYTHONIOENCODING are the Spark
# container's values; they did not hold (fp32_f0_s1337, job 35038853: the C locale changed mid-run), so
# Python's UTF-8 mode (PYTHONUTF8=1) fixes the default open() encoding to UTF-8 whatever that state is (D24).
LOCALE_BEFORE="LANG=${LANG:-} LC_ALL=${LC_ALL:-} PYTHONIOENCODING=${PYTHONIOENCODING:-} PYTHONUTF8=${PYTHONUTF8:-}; python preferred encoding $(python -c 'import locale; print(locale.getpreferredencoding(False))' 2>&1)"
export LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8 PYTHONUTF8=1

RES="results/pin_alpine/$RUN_ID"
RUN="$PIN_SCRATCH/$RUN_ID"
if [ -e "$RES" ] || [ -e "$RUN" ]; then echo "refusing: $RES or $RUN exists"; exit 1; fi
mkdir -p "$RUN"
ln -s "$RUN" "$RES"
{
  echo "job $SLURM_JOB_ID on $(hostname) start $(date -Is); account $SLURM_JOB_ACCOUNT partition $SLURM_JOB_PARTITION qos $SLURM_JOB_QOS gres ${SLURM_JOB_GPUS:-} $(scontrol show job $SLURM_JOB_ID | grep -o "TresPerNode=[^ ]*")"
  echo "code $(git rev-parse HEAD); src/scripts clean: $(git diff --quiet HEAD -- src scripts configs && echo yes || echo NO)"
  echo "upstream $(git -C third_party/loco-llm rev-parse HEAD); submodule clean: $(test -z "$(git -C third_party/loco-llm status --porcelain)" && echo yes || echo NO)"
  echo "env $CONDA_PREFIX; module $MINIFORGE_MODULE; python $(python -V 2>&1)"
  echo "RUN_ID=$RUN_ID CONFIG=$CONFIG FORMATS=$FORMATS SPLITS=$SPLITS EXTRA=$EXTRA"
  nvidia-smi
} > "$RUN/job_info.txt" 2>&1
# Locale guard: record what the job sees and stop before the model loads unless Python writes UTF-8
{
  echo "locale before the exports: $LOCALE_BEFORE"
  echo "locale env: LANG=${LANG:-} LC_ALL=${LC_ALL:-} PYTHONIOENCODING=${PYTHONIOENCODING:-} PYTHONUTF8=${PYTHONUTF8:-}"
  echo "locale -a (utf): $(locale -a 2>&1 | grep -i utf | tr '\n' ' ')"
} >> "$RUN/job_info.txt" 2>&1
ENC=$(python -c 'import locale, sys; print(locale.getpreferredencoding(False), sys.flags.utf8_mode)')
echo "python preferred encoding and utf8_mode: $ENC" >> "$RUN/job_info.txt"
case "$(echo "$ENC" | tr -d '-' | tr '[:upper:]' '[:lower:]')" in
  "utf8 1") ;;
  *) echo "LOCALE GUARD: preferred encoding and utf8_mode '$ENC' is not 'UTF-8 1'; stopping before the model loads" | tee -a "$RUN/job_info.txt"
     echo "exit 3 end $(date -Is) (locale guard)" > "$RUN/exit_status.txt"; exit 3 ;;
esac
# GPU memory sample once a minute (-l 60 loop interval in seconds), stopped when the run ends
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 60 > "$RUN/gpu_memory.csv" &
SMI=$!
set +e
# shellcheck disable=SC2086  # FORMATS, SPLITS and EXTRA are word lists on purpose
# Locale watcher (diag/sitecustomize.py) for the driver only: on PYTHONPATH and active for this command alone
PYTHONPATH="$PWD/scripts/pin_alpine/diag${PYTHONPATH:+:$PYTHONPATH}" LOCO_LOCALE_WATCH="$RUN/locale_watch.txt" \
scripts/upstream_env.sh python "$PWD/scripts/v10/run_released_eval.py" --config "$CONFIG" \
    --formats $FORMATS --splits $SPLITS --check PIN-ALPINE --out-dir "$RES" \
    --phase D23b --env-lock "$LOCO_ENV_LOCK" --container-tag "none (conda env loco_lms_pinned)" \
    $EXTRA > "$RUN/run.txt" 2>&1
# --phase, --env-lock, --container-tag: provenance fields of the results JSON (the driver's defaults are the Spark's)
STATUS=$?
set -e
kill "$SMI" || true
{
  echo "exit $STATUS end $(date -Is)"
  echo "device-side assert lines: $(grep -c 'srcIndex < srcSelectDimSize' "$RUN/run.txt" || true)"
  grep -m1 -E 'CUDA error|Error|Traceback' "$RUN/run.txt" || true
} > "$RUN/exit_status.txt"
cat "$RUN/exit_status.txt"
exit "$STATUS"
