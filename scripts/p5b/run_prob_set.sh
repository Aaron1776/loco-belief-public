#!/usr/bin/env bash
# P5b launcher (D31 b, D36): the probability-level evaluation on the Spark host, from the main clone.
#
#   scripts/p5b/run_prob_set.sh <mode>
#
# Modes:
#   dryrun    CPU (GPU hidden): scripts/p5b/run_prob_eval.py --dry-run for the eleven tags: the prompt
#             lists, the checks against each tag's generation run (outputs log and sidecar; the base
#             model has none yet and is checked against the dataset templates) and the scoring path.
#             Output results/p5b/checks/dryrun/<tag>.json. Verification 5b.1.
#   gpucheck  GPU: scripts/p5b/gpu_check.py (5b.1-gpu). Output results/p5b/checks/gpu_check.{json,md}.
#   first     GPU: the base model (tag base_4bit), the first checkpoint, whose time is reported before
#             the rest (D36 h). Output results/p5b/base_4bit/.
#   rest      GPU then CPU, stopping at the first failing job: the ten epoch-4 checkpoints (Phase 4 runs
#             2 and 3, Phase 5 runs 1 to 8); the base generation run (tag base_4bit_gen, calibration
#             formats 0 and 1 with --fix-f3 --fix-f4 --fix-f7 --log-gen-tokens, one job per format as
#             the Phase 5 control tags, D36 e); its re-scoring (scripts/p4/rescore.py, CPU); the
#             attach of base_4bit to it (CPU); the layout cross-check on implication_ren_LS_1337
#             (GPU, D36 f).
#   FROM=<step> (environment, rest only, default empty: from the start) resumes the rest chain at that
#             step, skipping the ones before it (no rerun of completed steps). Steps in order: the ten tags,
#             base_4bit_gen_f0, base_4bit_gen_f1, rescore_base_4bit_gen, attach_base_4bit,
#             layout_implication_ren_LS_1337. An unknown step name is refused (exit 2).
# Every job logs "start <out>" and "end <out> exit=<n>" in results/p5b/eval_log.txt; each job's output
# goes to <out>/run.txt (the dry runs to results/p5b/checks/dryrun/<tag>.txt). PRINT_ONLY=1
# (environment, default 0) prints every docker command, one argument per line after a "--- command"
# line, and runs nothing. docker exec flags as scripts/p4/run_eval_set.sh; CPU jobs also set
# CUDA_VISIBLE_DEVICES= (GPU hidden).
set -uo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <dryrun|gpucheck|first|rest>" >&2; exit 2; fi
MODE="$1"
case "$MODE" in dryrun|gpucheck|first|rest) ;; *) echo "bad mode: $MODE" >&2; exit 2 ;; esac
PRINT_ONLY="${PRINT_ONLY:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
P=results/p5b
[ "$PRINT_ONLY" = 1 ] || mkdir -p "$P/checks/dryrun"
LOG="$P/eval_log.txt"
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
DC=(docker exec -u 1000:1000 -w /workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
DRV=/workspace/scripts/p5b/run_prob_eval.py
BASECFG=configs/p5b/eval_llama2_7b_base_4bit.json
log() { [ "$PRINT_ONLY" = 1 ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
show() { printf -- '--- command\n'; printf '%s\n' "$@"; }

# tag|config|generation run|training results.json ("-" for none)
TAGS=(
    "implication_F123467_r2|configs/p4/eval_llama2_7b_implication_F123467_r2_ep4_4bit.json|results/p4/implication_F123467_r2|results/p4/4_implication_published_f01_1337_F123467_r2/results.json"
    "all_F123467|configs/p4/eval_llama2_7b_all_F123467_ep4_4bit.json|results/p4/all_F123467|results/p4/4_all_published_f01_1337_F123467/results.json"
    "implication_pub_1338|configs/p5/eval_llama2_7b_implication_pub_1338_ep4_4bit.json|results/p5/implication_pub_1338|results/p5/5_implication_published_f01_1338_F123467/results.json"
    "all_pub_1338|configs/p5/eval_llama2_7b_all_pub_1338_ep4_4bit.json|results/p5/all_pub_1338|results/p5/5_all_published_f01_1338_F123467/results.json"
    "implication_ren_LS_1337|configs/p5/eval_llama2_7b_implication_ren_LS_1337_ep4_4bit.json|results/p5/implication_ren_LS_1337|results/p5/5_implication_renormalized_f01_1337_F123467_LS/results.json"
    "implication_ren_LS_1338|configs/p5/eval_llama2_7b_implication_ren_LS_1338_ep4_4bit.json|results/p5/implication_ren_LS_1338|results/p5/5_implication_renormalized_f01_1338_F123467_LS/results.json"
    "all_ren_LS_1337|configs/p5/eval_llama2_7b_all_ren_LS_1337_ep4_4bit.json|results/p5/all_ren_LS_1337|results/p5/5_all_renormalized_f01_1337_F123467_LS/results.json"
    "all_ren_LS_1338|configs/p5/eval_llama2_7b_all_ren_LS_1338_ep4_4bit.json|results/p5/all_ren_LS_1338|results/p5/5_all_renormalized_f01_1338_F123467_LS/results.json"
    "implication_ren_EPS_1337|configs/p5/eval_llama2_7b_implication_ren_EPS_1337_ep4_4bit.json|results/p5/implication_ren_EPS_1337|results/p5/5_implication_renormalized_f01_1337_F123467_EPS/results.json"
    "implication_ren_LS_1337_lr1p5e-4|configs/p5/eval_llama2_7b_implication_ren_LS_1337_lr1p5e-4_ep4_4bit.json|results/p5/implication_ren_LS_1337_lr1p5e-4|results/p5/5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4/results.json"
)

# job <out dir> <gpu|cpu> <args...>: run one command in loco (cpu: GPU hidden), output to <out>/run.txt
job() {
    local out="$1" dev="$2"; shift 2
    local cmd
    if [ "$dev" = gpu ]; then cmd=("${DX[@]}" "$@"); else cmd=("${DC[@]}" "$@"); fi
    if [ "$PRINT_ONLY" = 1 ]; then show "${cmd[@]}"; return 0; fi
    mkdir -p "$out"
    log "start $out git $H"
    "${cmd[@]}" > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end $out exit=$st"
    return "$st"
}

model_job() {  # model_job <tag> <config> <gen run or -> <train results or -> [extra args]
    local tag="$1" cfg="$2" gen="$3" tr="$4"; shift 4
    local args=("$DRV" --tag "$tag" --config "$cfg" --formats 0 1)
    [ "$gen" = - ] || args+=(--gen-run "$gen")
    [ "$tr" = - ] || args+=(--train-results "$tr")
    if [ "$#" -gt 0 ] && [ "$1" = --layout-check ]; then
        job "$P/checks/layout_$tag" gpu "${args[@]}" --layout-check --out-dir "$P/checks/layout_$tag"
    else
        job "$P/$tag" gpu "${args[@]}" --out-dir "$P/$tag"
    fi
}

case "$MODE" in
dryrun)
    for row in "${TAGS[@]}" "base_4bit|$BASECFG|-|-"; do
        IFS='|' read -r tag cfg gen tr <<< "$row"
        args=("$DRV" --tag "$tag" --config "$cfg" --formats 0 1 --dry-run --out-dir "$P/checks/dryrun/$tag")
        [ "$gen" = - ] || args+=(--gen-run "$gen")
        cmd=("${DC[@]}" "${args[@]}")
        if [ "$PRINT_ONLY" = 1 ]; then show "${cmd[@]}"; continue; fi
        log "start dryrun $tag git $H"
        "${cmd[@]}" > "$P/checks/dryrun/$tag.txt" 2>&1
        st=$?
        echo "exit=$st" >> "$P/checks/dryrun/$tag.txt"
        log "end dryrun $tag exit=$st"
        [ "$st" -eq 0 ] || exit "$st"
    done
    log "dryrun: done"
    ;;
gpucheck)
    job "$P/checks/gpu_check_run" gpu /workspace/scripts/p5b/gpu_check.py --out "$P/checks/gpu_check" || exit $?
    ;;
first)
    model_job base_4bit "$BASECFG" - - || exit $?
    log "first: done"
    ;;
rest)
    STEPS=()
    for row in "${TAGS[@]}"; do STEPS+=("${row%%|*}"); done
    STEPS+=(base_4bit_gen_f0 base_4bit_gen_f1 rescore_base_4bit_gen attach_base_4bit layout_implication_ren_LS_1337)
    FROM="${FROM:-}"
    started=1
    if [ -n "$FROM" ]; then
        started=0
        found=0
        for st in "${STEPS[@]}"; do [ "$st" = "$FROM" ] && found=1; done
        if [ "$found" -eq 0 ]; then echo "unknown FROM step: $FROM" >&2; exit 2; fi
        log "rest: resumed from $FROM"
    fi
    want() { if [ "$started" -eq 0 ] && [ "$1" = "$FROM" ]; then started=1; fi; [ "$started" -eq 1 ]; }
    for row in "${TAGS[@]}"; do
        IFS='|' read -r tag cfg gen tr <<< "$row"
        if want "$tag"; then model_job "$tag" "$cfg" "$gen" "$tr" || exit $?; fi
    done
    for k in 0 1; do
        if want "base_4bit_gen_f$k"; then
            job "$P/base_4bit_gen/4bit_f${k}_s1337" gpu /workspace/scripts/v10/run_released_eval.py --config "$BASECFG" --log-gen-tokens \
                --check 5b.2-base_4bit_gen --phase 5b --fix-f3 --fix-f4 --fix-f7 --formats "$k" --splits calibration \
                --out-dir "$P/base_4bit_gen/4bit_f${k}_s1337" || exit $?
        fi
    done
    if want rescore_base_4bit_gen; then
        job "$P/rescored/base_4bit_gen" cpu /workspace/scripts/p4/rescore.py --runs "$P/base_4bit_gen/4bit_f0_s1337" "$P/base_4bit_gen/4bit_f1_s1337" \
            --out "$P/rescored/base_4bit_gen" || exit $?
    fi
    if want attach_base_4bit; then
        job "$P/base_4bit/attach" cpu "$DRV" --tag base_4bit --config "$BASECFG" --formats 0 1 --gen-run "$P/base_4bit_gen" \
            --attach --out-dir "$P/base_4bit" || exit $?
    fi
    if want layout_implication_ren_LS_1337; then
        row="${TAGS[4]}"
        IFS='|' read -r tag cfg gen tr <<< "$row"
        model_job "$tag" "$cfg" "$gen" "$tr" --layout-check || exit $?
    fi
    log "rest: done"
    ;;
esac
