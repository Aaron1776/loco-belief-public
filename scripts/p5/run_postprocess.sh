#!/usr/bin/env bash
# Phase 5 (5.2, 5.3; D30): CPU post-processing of one Phase 5 training run and its evaluation set, on
# the Spark host from the main clone. No model is loaded and the GPU is hidden from every process
# (CUDA_VISIBLE_DEVICES is empty), so this may run while the GPU is busy. The Phase 4 script
# scripts/p4/run_postprocess.sh is not changed; this one calls the same Python tools.
#
#   scripts/p5/run_postprocess.sh <tag>
#   tags: implication_pub_1338 all_pub_1338 implication_ren_LS_1337 implication_ren_LS_1338 all_ren_LS_1337
#   (P7, D39: implication_mass_1337 all_mass_1337, results under results/p7/; D41: implication_mass_1338
#   all_mass_1338, order reference Phase 5 runs 1 and 2, the published runs with the same two seeds)
#         all_ren_LS_1338 implication_ren_EPS_1337 implication_ren_LS_1337_lr1p5e-4
#
# Steps, each with its stdout under results/p5/<tag>/post/ and an "exit=" line; the first failing
# step stops the script, except the order check, whose difference is recorded and does not stop it:
#   rescore     scripts/p4/rescore.py on every evaluation directory of the tag and on the training
#               run (substring identity with every recorded score, F4, label_prefix, the token
#               parsers). Output results/p5/rescored/<tag>/
#   eb_*        scripts/v9/summarize.py on the two EntailmentBank printouts (core tags)
#   order       scripts/p4/order_check.py against the reference of D30 (i): Phase 4 run 2 for the
#               seed-1337 F-IMP runs, Phase 4 run 3 for the seed-1337 SUPER run, the D28 control for
#               the seed-1338 F-IMP runs, Phase 4 run 3 for the seed-1338 SUPER runs (Python-side
#               items are the pass condition there)
#   compare     scripts/p4/train_log_tables.py compare, the Phase 4 run of the same variant and seed
#               1337 (run 2 or run 3) against this run, batch by batch
#   rise        scripts/p4/train_log_tables.py rise for this run
#   cap         scripts/p4/cap_multiples.py for this run, the EPS cap rule unchanged; for a run with the
#               log-space model count one sentence is appended to the markdown (D30 g)
#   train       scripts/p4/summarize.py train: this run and its Phase 4 reference, each next to Phase 3
#   eval        scripts/p4/summarize.py eval: the Phase 4 cell of the same variant (reference), this
#               run's final, epoch-3 and in-run rows under every parser, the paper's row
#   first_ids   scripts/p4/first_id_counts.py over every recorder sidecar of the tag
#   spread      scripts/p5/spread.py on the final and the epoch-3 checkpoint (D29 c)
#   appendix_d  scripts/p5/summarize.py appendix_d: results/p5/<tag>/results_appendix_d.json
#   gzip        outputs logs and sidecars above 500 KB are gzipped (gzip -9; readers accept .gz)
# docker exec flags: -u 1000:1000 the host user; -w /workspace the repository; -e PYTHONPATH=/workspace
# for `src` imports; -e CUDA_VISIBLE_DEVICES= hides the GPU; -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1
# no network; -e LOCO_CODE_GIT_HASH records the commit.
set -uo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <tag>" >&2; exit 2; fi
TAG="$1"
CTRL=0; LS=0; PH=5
P4R2=results/p4/4_implication_published_f01_1337_F123467_r2
P4R3=results/p4/4_all_published_f01_1337_F123467
P4CTL=results/p4/4_implication_published_f01_1338
P5R1=results/p5/5_implication_published_f01_1338_F123467
P5R2=results/p5/5_all_published_f01_1338_F123467
case "$TAG" in
    implication_pub_1338)     VARIANT=implication; RUN_ID=5_implication_published_f01_1338_F123467;       ORDER_REF=$P4CTL; LABEL="Phase 5 published, seed 1338" ;;
    all_pub_1338)             VARIANT=all;         RUN_ID=5_all_published_f01_1338_F123467;               ORDER_REF=$P4R3;  LABEL="Phase 5 published, seed 1338" ;;
    implication_ren_LS_1337)  VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1337_F123467_LS; ORDER_REF=$P4R2;  LABEL="Phase 5 renormalized, log-space count, seed 1337"; LS=1 ;;
    implication_ren_LS_1338)  VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1338_F123467_LS; ORDER_REF=$P4CTL; LABEL="Phase 5 renormalized, log-space count, seed 1338"; LS=1 ;;
    all_ren_LS_1337)          VARIANT=all;         RUN_ID=5_all_renormalized_f01_1337_F123467_LS;         ORDER_REF=$P4R3;  LABEL="Phase 5 renormalized, log-space count, seed 1337"; LS=1 ;;
    all_ren_LS_1338)          VARIANT=all;         RUN_ID=5_all_renormalized_f01_1338_F123467_LS;         ORDER_REF=$P4R3;  LABEL="Phase 5 renormalized, log-space count, seed 1338"; LS=1 ;;
    implication_ren_EPS_1337) VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1337_F123467_EPS; ORDER_REF=$P4R2; LABEL="Phase 5 renormalized, EPS count (single-factor check), seed 1337"; CTRL=1 ;;
    implication_ren_LS_1337_lr1p5e-4) VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4; ORDER_REF=$P4R2; LABEL="Phase 5 renormalized, log-space count, lr 1.5e-4, seed 1337"; CTRL=1; LS=1 ;;
    implication_mass_1337)    VARIANT=implication; RUN_ID=7_implication_renormalized_f01_1337_F123467_LS_M1; ORDER_REF=$P4R2; LABEL="P7 two-label vocabulary readout (renormalized log-space plus label-pair mass, weight 1), seed 1337"; LS=1; PH=7 ;;
    all_mass_1337)            VARIANT=all;         RUN_ID=7_all_renormalized_f01_1337_F123467_LS_M1;         ORDER_REF=$P4R3; LABEL="P7 two-label vocabulary readout (renormalized log-space plus label-pair mass, weight 1), seed 1337"; LS=1; PH=7 ;;
    implication_mass_1338)    VARIANT=implication; RUN_ID=7_implication_renormalized_f01_1338_F123467_LS_M1; ORDER_REF=$P5R1; LABEL="P7 two-label vocabulary readout (renormalized log-space plus label-pair mass, weight 1), seed 1338"; LS=1; PH=7 ;;
    all_mass_1338)            VARIANT=all;         RUN_ID=7_all_renormalized_f01_1338_F123467_LS_M1;         ORDER_REF=$P5R2; LABEL="P7 two-label vocabulary readout (renormalized log-space plus label-pair mass, weight 1), seed 1338"; LS=1; PH=7 ;;
    *) echo "bad tag: $TAG" >&2; exit 2 ;;
esac
if [ "$VARIANT" = implication ]; then P4REF=$P4R2; P4TAG=implication_F123467_r2; else P4REF=$P4R3; P4TAG=all_F123467; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if ! grep -q "$TAG: evaluation set done" "results/p$PH/eval_log.txt" 2>/dev/null; then
    echo "evaluation set of $TAG is not marked done in results/p$PH/eval_log.txt" >&2; exit 1
fi
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
# scripts/v9/summarize.py takes paths relative to the working directory and scripts/upstream_env.sh runs
# in a temporary directory, so the EntailmentBank steps and the table scripts call python in /workspace.
DP=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco python)
P="results/p$PH"
POST="$P/$TAG/post"
mkdir -p "$POST" "$P/checks"
TRAIN="$P/$RUN_ID"
RES="$P/rescored/$TAG"

step() {
    local name="$1"; shift
    "$@" > "$POST/$name.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$POST/$name.txt"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $TAG $name exit=$st git $H"
    return "$st"
}

EVAL_DIRS=("$P/$TAG/4bit_f0_s1337" "$P/$TAG/4bit_f1_s1337")
if [ "$CTRL" -eq 0 ]; then EVAL_DIRS+=("$P/$TAG/4bit_f2_s1337" "$P/$TAG/4bit_f3_s1337"); fi
EVAL_DIRS+=("$P/${TAG}_ep3/4bit_f0_s1337" "$P/${TAG}_ep3/4bit_f1_s1337")
for d in "${EVAL_DIRS[@]}"; do
    if [ ! -f "$d/scores.json" ]; then echo "missing $d/scores.json" >&2; exit 1; fi
done

step rescore "${DX[@]}" /workspace/scripts/p4/rescore.py --runs "${EVAL_DIRS[@]}" --train-runs "$TRAIN" --out "$RES" || exit $?
if [ "$CTRL" -eq 0 ]; then
    step eb_released "${DP[@]}" scripts/v9/summarize.py "$P/$TAG/eb_released/run.txt" "$P/$TAG/eb_released/eb_released.json" || exit $?
    step eb_ours "${DP[@]}" scripts/v9/summarize.py "$P/$TAG/eb_ours/run.txt" "$P/$TAG/eb_ours/eb_ours.json" --labels yes no || exit $?
fi
step order "${DP[@]}" scripts/p4/order_check.py --run "$TRAIN" --ref "$ORDER_REF" --out "$P/checks/order_$TAG" || true
step compare "${DX[@]}" /workspace/scripts/p4/train_log_tables.py compare --a "$P4REF" --b "$TRAIN" --out "$P/checks/${TAG}_vs_p4_train_log" || exit $?
step rise "${DX[@]}" /workspace/scripts/p4/train_log_tables.py rise --runs "$TRAIN" --out "$P/checks/loss_rise_$TAG" || exit $?
step cap "${DP[@]}" scripts/p4/cap_multiples.py --runs "$TRAIN" --out "$P/checks/cap_multiples_$TAG" || exit $?
if [ "$LS" -eq 1 ]; then
    printf '\nThis run uses the log-space model count (--log-space-wmc), whose semantic loss has no EPS term, so no cap exists in this formulation; the table above applies the EPS cap rule unchanged.\n' >> "$P/checks/cap_multiples_$TAG.md"
fi
step train "${DX[@]}" /workspace/scripts/p4/summarize.py train --runs "$P4REF" "$TRAIN" --out "$P/$TAG/summary_train" || exit $?

r() { echo "$RES/$(echo "$1" | sed 's#/#__#g').json"; }
P4RES="results/p4/rescored/$P4TAG"
SRC=()
for k in 0 1 2 3; do SRC+=(--source "Phase 4 published, seed 1337, epoch 4=$P4RES/results__p4__${P4TAG}__4bit_f${k}_s1337.json"); done
for k in 0 1; do SRC+=(--source "Phase 4 published, seed 1337, epoch 3=$P4RES/results__p4__${P4TAG}_ep3__4bit_f${k}_s1337.json"); done
for d in "${EVAL_DIRS[@]}"; do
    case "$d" in *_ep3/*) ep=3 ;; *) ep=4 ;; esac
    SRC+=(--source "$LABEL, epoch $ep=$(r "$d")")
done
SRC+=(--source "$LABEL, epoch 4, in-run test (training process)=$(r "$TRAIN")")
step eval "${DX[@]}" /workspace/scripts/p4/summarize.py eval --title "$VARIANT, $LABEL ($RUN_ID)" "${SRC[@]}" --paper "$VARIANT" --out "$P/$TAG/summary_eval" || exit $?

mapfile -t SIDECARS < <(find "${EVAL_DIRS[@]}" "$TRAIN" -name '*.gen_tokens.jsonl*' | sed 's/\.gz$//' | sort -u)
step first_ids "${DX[@]}" /workspace/scripts/p4/first_id_counts.py --sidecars "${SIDECARS[@]}" --out "$P/$TAG/first_id_counts" || exit $?

SP=()
for d in "${EVAL_DIRS[@]}"; do
    case "$d" in *_ep3/*) ep=3 ;; *) ep=4 ;; esac
    SP+=(--source "$TAG, epoch $ep=$(r "$d")")
done
step spread "${DP[@]}" scripts/p5/spread.py "${SP[@]}" --title "Cross-format spread, $TAG ($RUN_ID)" --out "$P/$TAG/spread" || exit $?
step appendix_d "${DP[@]}" scripts/p5/summarize.py appendix_d --train "$TRAIN" --tag "$TAG" --phase "$PH" --out "$P/$TAG/results_appendix_d.json" || exit $?

find "$P/$TAG" "$P/${TAG}_ep3" "$TRAIN" -type f \( -name 'outputs_*.log' -o -name '*.gen_tokens.jsonl' \) -size +500k -print -exec gzip -9 {} \; > "$POST/gzip.txt" 2>&1
echo "exit=$?" >> "$POST/gzip.txt"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $TAG post-processing done"
