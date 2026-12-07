#!/usr/bin/env bash
# Phase 4 (4.3): evaluate the checkpoints of one training run, one GPU process at a time, on the
# Spark host inside tmux from the main clone.
#
#   scripts/p4/run_eval_set.sh <implication_F1|implication_F123467|implication_F123467_r2|all_F123467|implication_ctrl1338> [all|f23]
#
# Jobs, in order (D27 e; Path B, 4-bit state-dict loader, seed 1337, generated-token recorder on):
#   1, 2   final checkpoint (epoch 4), formats 0 and 1, calibration then silver
#   2a, 2b final checkpoint, calibration split only, formats 2 and 3, same condition as jobs 1, 2
#          (D27 j: the like-for-like cells of the paper's Tables 8 and 9)
#   3, 4   EntailmentBank, released script and the ours [yes, no] variant (the runner has no recorder)
#   5, 6   only for the all-fixes runs: final checkpoint, calibration split, formats 0 and 1, with
#          right padding as released (control that separates the training fixes from the padding)
#   7, 8   epoch-3 checkpoint, calibration split, formats 0 and 1, same condition as jobs 1, 2
# Condition: implication_F1 is evaluated exactly as in Phase 3 (right padding, shim S-gen-pad,
# released scorer; F4 and label_prefix come from scripts/p4/rescore.py on the same logs). The
# all-fixes runs are evaluated with --fix-f3 --fix-f4 --fix-f7.
# Each job writes <out>/run.txt (EntailmentBank: stderr to <out>/stderr.txt) and an "exit=" line;
# UTC start and end lines go to results/p4/eval_log.txt. The first failing job stops the set.
# Tag implication_F123467_r2 is the repeat of the all-fixes F-IMP run after the first was stopped
# (D27 l); the tag implication_F123467 names the stopped run, which is not evaluated.
# Tag implication_ctrl1338 is the control run of D28 (released code, torch seed 1338): only the
# calibration jobs of the final and the epoch-3 checkpoint, formats 0 and 1, as released, recorder on.
# Second argument: all (default) runs every job; f23 runs only jobs 2a and 2b, for a set that
# was evaluated before they were added (run 1).
# Phase 5 tags (D30), results under results/p5/, configs configs/p5/, checks 5.3-<tag>, log
# results/p5/eval_log.txt, all with --fix-f3 --fix-f4 --fix-f7 (EntailmentBank --fix-f3 --fix-f7):
#   implication_pub_1338, all_pub_1338, implication_ren_LS_1337, implication_ren_LS_1338,
#   all_ren_LS_1337, all_ren_LS_1338   jobs 1, 2, 2a, 2b, 3, 4, 7, 8 (no right-padded control)
#   implication_ren_EPS_1337, implication_ren_LS_1337_lr1p5e-4   calibration only: final and epoch-3
#                                      checkpoints, formats 0 and 1
# P7 tags (D38, D39), results under results/p7/, configs configs/p7/, checks 7.3-<tag>, log
# results/p7/eval_log.txt, the Phase 5 condition: implication_mass_1337, all_mass_1337, and the second seed of D41,
#   implication_mass_1338, all_mass_1338 (torch seed 1338)   jobs 1, 2 on the
#                                      calibration split only (CAL=1), 2a, 2b, 3, 4, 7, 8 (no silver)
# PRINT_ONLY=1 (environment, default 0) prints every docker command, one argument per line after a
# "--- command" line, and runs nothing (no directory, no log line, no training exit check); every
# job then counts as exit 0. tests/test_p5_launchers.py compares the Phase 4 tags with the commands
# of this script at 6fc794d.
# docker exec flags as in scripts/p4/run_gpu_checks.sh.
set -uo pipefail
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then echo "usage: $0 <implication_F1|implication_F123467|implication_F123467_r2|all_F123467|implication_ctrl1338> [all|f23]" >&2; exit 2; fi
TAG="$1"
CTRL=0
CAL=0
PH=4
ALL_FIX_GEN=(--fix-f3 --fix-f4 --fix-f7)
ALL_FIX_EB=(--fix-f3 --fix-f7)
MODE="${2:-all}"
case "$MODE" in all|f23) ;; *) echo "bad mode: $MODE" >&2; exit 2 ;; esac
case "$TAG" in
    implication_F1)      VARIANT=implication; RUN_ID=4_implication_published_f01_1337_F1;      GEN=(--gen-pad-from-tokenizer); EBGEN=(--gen-pad-from-tokenizer); CONTROL=0 ;;
    implication_F123467) VARIANT=implication; RUN_ID=4_implication_published_f01_1337_F123467; GEN=(--fix-f3 --fix-f4 --fix-f7);  EBGEN=(--fix-f3 --fix-f7);         CONTROL=1 ;;
    implication_F123467_r2) VARIANT=implication; RUN_ID=4_implication_published_f01_1337_F123467_r2; GEN=(--fix-f3 --fix-f4 --fix-f7); EBGEN=(--fix-f3 --fix-f7); CONTROL=1 ;;
    all_F123467)         VARIANT=all;         RUN_ID=4_all_published_f01_1337_F123467;         GEN=(--fix-f3 --fix-f4 --fix-f7);  EBGEN=(--fix-f3 --fix-f7);         CONTROL=1 ;;
    implication_ctrl1338) VARIANT=implication; RUN_ID=4_implication_published_f01_1338;         GEN=(--gen-pad-from-tokenizer); EBGEN=(); CONTROL=0; CTRL=1 ;;
    implication_pub_1338)     PH=5; VARIANT=implication; RUN_ID=5_implication_published_f01_1338_F123467;      CONTROL=0 ;;
    all_pub_1338)             PH=5; VARIANT=all;         RUN_ID=5_all_published_f01_1338_F123467;              CONTROL=0 ;;
    implication_ren_LS_1337)  PH=5; VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1337_F123467_LS; CONTROL=0 ;;
    implication_ren_LS_1338)  PH=5; VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1338_F123467_LS; CONTROL=0 ;;
    all_ren_LS_1337)          PH=5; VARIANT=all;         RUN_ID=5_all_renormalized_f01_1337_F123467_LS;         CONTROL=0 ;;
    all_ren_LS_1338)          PH=5; VARIANT=all;         RUN_ID=5_all_renormalized_f01_1338_F123467_LS;         CONTROL=0 ;;
    implication_ren_EPS_1337) PH=5; VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1337_F123467_EPS; CONTROL=0; CTRL=1 ;;
    implication_ren_LS_1337_lr1p5e-4) PH=5; VARIANT=implication; RUN_ID=5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4; CONTROL=0; CTRL=1 ;;
    implication_mass_1337) PH=7; VARIANT=implication; RUN_ID=7_implication_renormalized_f01_1337_F123467_LS_M1; CONTROL=0; CAL=1 ;;
    all_mass_1337)         PH=7; VARIANT=all;         RUN_ID=7_all_renormalized_f01_1337_F123467_LS_M1;         CONTROL=0; CAL=1 ;;
    implication_mass_1338) PH=7; VARIANT=implication; RUN_ID=7_implication_renormalized_f01_1338_F123467_LS_M1; CONTROL=0; CAL=1 ;;
    all_mass_1338)         PH=7; VARIANT=all;         RUN_ID=7_all_renormalized_f01_1338_F123467_LS_M1;         CONTROL=0; CAL=1 ;;
    *) echo "bad tag: $TAG" >&2; exit 2 ;;
esac
if [ "$PH" = 5 ] || [ "$PH" = 7 ]; then GEN=("${ALL_FIX_GEN[@]}"); EBGEN=("${ALL_FIX_EB[@]}"); fi
SPL=()
if [ "$CAL" -eq 1 ]; then SPL=(--splits calibration); fi
P="results/p$PH"
CK="4.3"; if [ "$PH" = 5 ]; then CK="5.3"; fi; if [ "$PH" = 7 ]; then CK="7.3"; fi
PRINT_ONLY="${PRINT_ONLY:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
[ "$PRINT_ONLY" = 1 ] || mkdir -p "$P"
LOG="$P/eval_log.txt"
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
TRAIN="$P/$RUN_ID/results.json"
CKPT4="checkpoints/$RUN_ID/epoch-4-${VARIANT}_Llama-2-7b-hf"
log() { [ "$PRINT_ONLY" = 1 ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
show() { printf -- '--- command\n'; printf '%s\n' "$@"; }

if [ "$PRINT_ONLY" != 1 ] && ! grep -q '^== exit=0 ' "$P/$RUN_ID/run.txt" 2>/dev/null; then
    log "$TAG: training run $RUN_ID has no exit=0 line; nothing evaluated"
    exit 1
fi

# bb <out dir> <config> <check> <extra driver args...>
bb() {
    local out="$1" cfg="$2" check="$3"; shift 3
    local cmd=("${DX[@]}" /workspace/scripts/v10/run_released_eval.py --config "$cfg" --checkpoint-load peft-state-dict --log-gen-tokens
        --train-results "$TRAIN" --check "$check" --phase "$PH" --variant "$VARIANT" "$@" --out-dir "$out")
    if [ "$PRINT_ONLY" = 1 ]; then show "${cmd[@]}"; return 0; fi
    mkdir -p "$out"
    log "start $out git $H"
    "${cmd[@]}" > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end $out exit=$st"
    return "$st"
}
# eb <out dir> <released|ours>
eb() {
    local out="$1" which="$2"
    local cmd=("${DX[@]}" /workspace/scripts/p3/run_eval_entailmentbank_ckpt.py --checkpoint "$CKPT4" --variant "$which" "${EBGEN[@]}" --check "$CK-EB")
    if [ "$PRINT_ONLY" = 1 ]; then show "${cmd[@]}"; return 0; fi
    mkdir -p "$out"
    log "start $out git $H"
    "${cmd[@]}" > "$out/run.txt" 2> "$out/stderr.txt"
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end $out exit=$st"
    return "$st"
}

CFG4="configs/p$PH/eval_llama2_7b_${TAG}_ep4_4bit.json"
CFG3="configs/p$PH/eval_llama2_7b_${TAG}_ep3_4bit.json"
# formats 2 and 3 of the final checkpoint, calibration split only (D27 j)
f23() {
    for k in 2 3; do
        bb "$P/$TAG/4bit_f${k}_s1337" "$CFG4" "$CK-$TAG" "${GEN[@]}" --formats "$k" --splits calibration || return $?
    done
}
if [ "$CTRL" -eq 1 ]; then
    for k in 0 1; do
        bb "$P/$TAG/4bit_f${k}_s1337" "$CFG4" "$CK-$TAG" "${GEN[@]}" --formats "$k" --splits calibration || exit $?
    done
    for k in 0 1; do
        bb "$P/${TAG}_ep3/4bit_f${k}_s1337" "$CFG3" "$CK-$TAG-ep3" "${GEN[@]}" --formats "$k" --splits calibration || exit $?
    done
    log "$TAG: evaluation set done"
    exit 0
fi
if [ "$MODE" = f23 ]; then
    f23 || exit $?
    log "$TAG: formats 2 and 3 on calibration done"
    exit 0
fi
for k in 0 1; do
    bb "$P/$TAG/4bit_f${k}_s1337" "$CFG4" "$CK-$TAG" "${GEN[@]}" --formats "$k" ${SPL[@]+"${SPL[@]}"} || exit $?
done
f23 || exit $?
eb "$P/$TAG/eb_released" released || exit $?
eb "$P/$TAG/eb_ours" ours || exit $?
if [ "$CONTROL" -eq 1 ]; then
    for k in 0 1; do
        bb "$P/$TAG/control_rightpad_4bit_f${k}_s1337" "$CFG4" "$CK-$TAG-control" --gen-pad-from-tokenizer --formats "$k" --splits calibration || exit $?
    done
fi
for k in 0 1; do
    bb "$P/${TAG}_ep3/4bit_f${k}_s1337" "$CFG3" "$CK-$TAG-ep3" "${GEN[@]}" --formats "$k" --splits calibration || exit $?
done
log "$TAG: evaluation set done"
