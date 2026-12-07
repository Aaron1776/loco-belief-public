#!/usr/bin/env bash
# Phase 4 (4.2, 4.3, 4.4): CPU post-processing of one training run and its evaluation set, on the
# Spark host from the main clone. No model is loaded and the GPU is hidden from every process
# (CUDA_VISIBLE_DEVICES is empty), so this may run while the GPU is busy.
#
#   scripts/p4/run_postprocess.sh <implication_F1|implication_F123467|implication_F123467_r2|all_F123467|implication_ctrl1338>
#
# Steps, each with its stdout under results/p4/<tag>/post/ and an "exit=" line; the first failing
# step stops the script:
#   1 rescore     scripts/p4/rescore.py on every evaluation directory of the tag and on the training
#                 run directory: substring (identity with the recorded scores), first_word (F4),
#                 label_prefix, and the two first-token parsers from the recorder sidecars.
#                 Output: results/p4/rescored/<tag>/
#   2 eb          scripts/v9/summarize.py on the two EntailmentBank printouts (released labels, and
#                 --labels yes no for the ours variant): substring and first-word answer classes.
#   3 compare     scripts/p4/train_log_tables.py compare, the Phase 3 run of the same variant
#                 against this run, batch by batch.
#                 For an all-fixes F-IMP run also against run 1 (F1 only), which saw the same batches.
#   3a order      scripts/p4/order_check.py: generator hashes at every epoch start, formats and E1
#                 batches against the reference run (run 1 for an all-fixes F-IMP run, the Phase 3 run
#                 of the variant otherwise; D27 l). A difference is recorded (exit 1 in order.txt) and
#                 does not stop the script.
#   4 rise        scripts/p4/train_log_tables.py rise for this run (epoch 4 against the epoch-3 maximum).
#                 For the control run also rise_three (Phase 3 F-IMP, run 1, control) and cap:
#                 scripts/p4/cap_multiples.py, batch losses at an integer multiple of the EPS cap
#                 23.0259, per epoch for the three runs (requested 2026-11-09).
#   5 train       scripts/p4/summarize.py train: per-epoch tables in the 3.2 layout next to Phase 3.
#   6 eval        scripts/p4/summarize.py eval: this run's rows next to the Phase 3 rows of the same
#                 variant under every parser, with the V8 range; an all-fixes F-IMP run also gets the
#                 run-1 (F1 only) final rows. Reference (first source): for
#                 SUPER the Phase 3 4-bit rows; for F-IMP the Phase 3 fp32 rows of formats 0 and 1,
#                 since Phase 3 F-IMP has a 4-bit run for format 0 only (listed as a second source).
#                 Formats 2 and 3 are calibration only (D27 j); Phase 3 has them for F-IMP in fp32.
#   7 first_ids   scripts/p4/first_id_counts.py over every recorder sidecar of the tag.
#   8 gzip        outputs logs and sidecars above 500 KB are gzipped (gzip -9, keeps nothing else;
#                 the readers of steps 1 and 7 accept the .gz files, so the script can be rerun).
# docker exec flags: -u 1000:1000 run as the host user; -w /workspace start in the repository;
# -e PYTHONPATH=/workspace so `src` imports resolve; -e CUDA_VISIBLE_DEVICES= hides the GPU;
# -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 no network; -e LOCO_CODE_GIT_HASH records the commit.
set -uo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <implication_F1|implication_F123467|implication_F123467_r2|all_F123467|implication_ctrl1338>" >&2; exit 2; fi
TAG="$1"
CTRL=0
P3R=results/p4/p3_rescored
case "$TAG" in
    implication_F1)      VARIANT=implication; RUN_ID=4_implication_published_f01_1337_F1;      CONTROL=0; LABEL="Phase 4 F1 only"; CMP=f1_vs_p3_train_log ;;
    implication_F123467) VARIANT=implication; RUN_ID=4_implication_published_f01_1337_F123467; CONTROL=1; LABEL="Phase 4 all fixes"; CMP=implication_F123467_vs_p3_train_log ;;
    implication_F123467_r2) VARIANT=implication; RUN_ID=4_implication_published_f01_1337_F123467_r2; CONTROL=1; LABEL="Phase 4 all fixes"; CMP=implication_F123467_r2_vs_p3_train_log ;;
    all_F123467)         VARIANT=all;         RUN_ID=4_all_published_f01_1337_F123467;         CONTROL=1; LABEL="Phase 4 all fixes"; CMP=all_F123467_vs_p3_train_log ;;
    implication_ctrl1338) VARIANT=implication; RUN_ID=4_implication_published_f01_1338;         CONTROL=0; LABEL="Phase 4 control, seed 1338, as released"; CMP=implication_ctrl1338_vs_p3_train_log; CTRL=1 ;;
    *) echo "bad tag: $TAG" >&2; exit 2 ;;
esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if ! grep -q "$TAG: evaluation set done" results/p4/eval_log.txt 2>/dev/null; then
    echo "evaluation set of $TAG is not marked done in results/p4/eval_log.txt" >&2; exit 1
fi
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
# scripts/v9/summarize.py takes paths relative to the working directory, and scripts/upstream_env.sh
# runs its command in a temporary directory, so step 2 calls python directly in /workspace.
DP=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco python)
POST="results/p4/$TAG/post"
mkdir -p "$POST"
TRAIN="results/p4/$RUN_ID"
P3TRAIN="results/p3/3_${VARIANT}_published_f01_1337"
RES="results/p4/rescored/$TAG"

# step <name> <command...>: stdout and stderr to $POST/<name>.txt, then the exit line
step() {
    local name="$1"; shift
    "$@" > "$POST/$name.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$POST/$name.txt"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $TAG $name exit=$st git $H"
    return "$st"
}

# formats 2 and 3 are calibration only (D27 j); the control run (D28) has formats 0 and 1 on calibration only
EVAL_DIRS=("results/p4/$TAG/4bit_f0_s1337" "results/p4/$TAG/4bit_f1_s1337")
if [ "$CTRL" -eq 0 ]; then EVAL_DIRS+=("results/p4/$TAG/4bit_f2_s1337" "results/p4/$TAG/4bit_f3_s1337"); fi
if [ "$CONTROL" -eq 1 ]; then
    EVAL_DIRS+=("results/p4/$TAG/control_rightpad_4bit_f0_s1337" "results/p4/$TAG/control_rightpad_4bit_f1_s1337")
fi
EVAL_DIRS+=("results/p4/${TAG}_ep3/4bit_f0_s1337" "results/p4/${TAG}_ep3/4bit_f1_s1337")
for d in "${EVAL_DIRS[@]}"; do
    if [ ! -f "$d/scores.json" ]; then echo "missing $d/scores.json" >&2; exit 1; fi
done

step rescore "${DX[@]}" /workspace/scripts/p4/rescore.py --runs "${EVAL_DIRS[@]}" --train-runs "$TRAIN" --out "$RES" || exit $?

if [ "$CTRL" -eq 0 ]; then
step eb_released "${DP[@]}" scripts/v9/summarize.py "results/p4/$TAG/eb_released/run.txt" "results/p4/$TAG/eb_released/eb_released.json" || exit $?
step eb_ours "${DP[@]}" scripts/v9/summarize.py "results/p4/$TAG/eb_ours/run.txt" "results/p4/$TAG/eb_ours/eb_ours.json" --labels yes no || exit $?
fi

step compare "${DX[@]}" /workspace/scripts/p4/train_log_tables.py compare --a "$P3TRAIN" --b "$TRAIN" --out "results/p4/checks/$CMP" || exit $?
RUN1=results/p4/4_implication_published_f01_1337_F1
ORDER_REF="$P3TRAIN"
if [ "$VARIANT" = implication ] && [ "$CONTROL" -eq 1 ]; then
    ORDER_REF="$RUN1"
    step compare_f1 "${DX[@]}" /workspace/scripts/p4/train_log_tables.py compare --a "$RUN1" --b "$TRAIN" --out "results/p4/checks/${TAG}_vs_f1_train_log" || exit $?
fi
step order "${DP[@]}" scripts/p4/order_check.py --run "$TRAIN" --ref "$ORDER_REF" --out "results/p4/checks/order_$TAG" || true
step rise "${DX[@]}" /workspace/scripts/p4/train_log_tables.py rise --runs "$TRAIN" --out "results/p4/checks/loss_rise_$TAG" || exit $?
if [ "$CTRL" -eq 1 ]; then
    # D28: Phase 3 F-IMP, run 1 and the control side by side, rise tables for all three
    step rise_three "${DX[@]}" /workspace/scripts/p4/train_log_tables.py rise --runs "$P3TRAIN" "$RUN1" "$TRAIN" --out "results/p4/checks/loss_rise_${TAG}_three" || exit $?
    # batch losses at an integer multiple of the EPS cap, per epoch, the three runs side by side;
    # --batches names the control's first three batches (batch 1 of the control is one cap)
    step cap "${DP[@]}" scripts/p4/cap_multiples.py --runs "$P3TRAIN" "$RUN1" "$TRAIN" --batches "$TRAIN:0:0,1,2" --out "results/p4/checks/cap_multiples_$TAG" || exit $?
    step train "${DX[@]}" /workspace/scripts/p4/summarize.py train --runs "$RUN1" "$TRAIN" --out "results/p4/$TAG/summary_train" || exit $?
else
    step train "${DX[@]}" /workspace/scripts/p4/summarize.py train --runs "$TRAIN" --out "results/p4/$TAG/summary_train" || exit $?
fi

# r <directory>: the re-scored file of an evaluation or training directory of this tag
r() { echo "$RES/$(echo "$1" | sed 's#/#__#g').json"; }
SRC=()
if [ "$VARIANT" = implication ]; then
    SRC+=(--source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f0_s1337.json"
          --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f1_s1337.json"
          --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f2_s1337.json"
          --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f3_s1337.json"
          --source "Phase 3, epoch 4, 4-bit=$P3R/results__p3__implication__4bit_f0_s1337.json")
else
    SRC+=(--source "Phase 3, epoch 4, 4-bit=$P3R/results__p3__all__4bit_f0_s1337.json"
          --source "Phase 3, epoch 4, 4-bit=$P3R/results__p3__all__4bit_f1_s1337.json")
fi
SRC+=(--source "Phase 3, epoch 3, 4-bit=$P3R/results__p3__${VARIANT}_ep3__4bit_f0_s1337.json"
      --source "Phase 3, epoch 3, 4-bit=$P3R/results__p3__${VARIANT}_ep3__4bit_f1_s1337.json"
      --source "$LABEL, epoch 4, 4-bit=$(r "results/p4/$TAG/4bit_f0_s1337")"
      --source "$LABEL, epoch 4, 4-bit=$(r "results/p4/$TAG/4bit_f1_s1337")")
if [ "$CTRL" -eq 0 ]; then
    SRC+=(--source "$LABEL, epoch 4, 4-bit=$(r "results/p4/$TAG/4bit_f2_s1337")"
          --source "$LABEL, epoch 4, 4-bit=$(r "results/p4/$TAG/4bit_f3_s1337")")
fi
if [ "$VARIANT" = implication ] && [ "$CONTROL" -eq 1 ]; then
    for k in 0 1 2 3; do
        SRC+=(--source "Phase 4 F1 only, epoch 4, 4-bit=results/p4/rescored/implication_F1/results__p4__implication_F1__4bit_f${k}_s1337.json")
    done
fi
if [ "$CTRL" -eq 1 ]; then
    for k in 0 1; do
        SRC+=(--source "Phase 4 F1 only, epoch 4, 4-bit=results/p4/rescored/implication_F1/results__p4__implication_F1__4bit_f${k}_s1337.json")
    done
fi
if [ "$CONTROL" -eq 1 ]; then
    SRC+=(--source "$LABEL, epoch 4, 4-bit, right-padded control=$(r "results/p4/$TAG/control_rightpad_4bit_f0_s1337")"
          --source "$LABEL, epoch 4, 4-bit, right-padded control=$(r "results/p4/$TAG/control_rightpad_4bit_f1_s1337")")
fi
SRC+=(--source "$LABEL, epoch 3, 4-bit=$(r "results/p4/${TAG}_ep3/4bit_f0_s1337")"
      --source "$LABEL, epoch 3, 4-bit=$(r "results/p4/${TAG}_ep3/4bit_f1_s1337")"
      --source "$LABEL, epoch 4, in-run test (training process)=$(r "$TRAIN")")
step eval "${DX[@]}" /workspace/scripts/p4/summarize.py eval --title "$VARIANT, $LABEL ($RUN_ID)" "${SRC[@]}" --out "results/p4/$TAG/summary_eval" || exit $?

# every recorder sidecar of the tag, by its uncompressed name (the reader resolves a .gz)
mapfile -t SIDECARS < <(find "${EVAL_DIRS[@]}" "$TRAIN" -name '*.gen_tokens.jsonl*' | sed 's/\.gz$//' | sort -u)
step first_ids "${DX[@]}" /workspace/scripts/p4/first_id_counts.py --sidecars "${SIDECARS[@]}" --out "results/p4/$TAG/first_id_counts" || exit $?

# find: -size +500k files above 500 KiB; gzip -9 best compression, replaces the file by <file>.gz
find "results/p4/$TAG" "results/p4/${TAG}_ep3" "$TRAIN" -type f \( -name 'outputs_*.log' -o -name '*.gen_tokens.jsonl' \) -size +500k -print -exec gzip -9 {} \; > "$POST/gzip.txt" 2>&1
echo "exit=$?" >> "$POST/gzip.txt"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $TAG post-processing done"
