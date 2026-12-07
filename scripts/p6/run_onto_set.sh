#!/usr/bin/env bash
# Phase 6.6 launcher (D37): the evaluation on the Mondo set, on the Spark host, from the main clone.
#
#   scripts/p6/run_onto_set.sh <dryrun|first|rest>
#
# Modes:
#   dryrun  CPU (GPU hidden): scripts/p6/run_onto_eval.py --dry-run for the twenty-one jobs below (data
#           checks, prompt lists, configuration and adapter files, label ids, metric assembly).
#           Output results/p6/eval/checks/dryrun/<job>.json. Verification 6.6.1.
#   first   GPU: base_4bit, corrected condition, generation and readings; its time and atomic accuracy
#           are reported before the rest (D37 j).
#   rest    GPU, stopping at the first failing job: the fifteen other corrected jobs, the three released
#           Phase 3 jobs (generation only) and the two sampling-range repeats with evaluation seed 1338
#           (generation only, D37 d).
#   FROM=<job> (environment, rest only) resumes the rest chain at that job, skipping the ones before it;
#           an unknown name is refused (exit 2).
# Every job logs "start <out>" and "end <out> exit=<n>" in results/p6/eval/eval_log.txt; its output goes
# to <out>/run.txt (the dry runs to results/p6/eval/checks/dryrun/<job>.txt). PRINT_ONLY=1 prints every
# docker command, one argument per line after a "--- command" line, and runs nothing. docker exec flags
# as scripts/p4/run_eval_set.sh; CPU jobs also set CUDA_VISIBLE_DEVICES= (GPU hidden).
set -uo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <dryrun|first|rest>" >&2; exit 2; fi
MODE="$1"
case "$MODE" in dryrun|first|rest) ;; *) echo "bad mode: $MODE" >&2; exit 2 ;; esac
PRINT_ONLY="${PRINT_ONLY:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
P=results/p6/eval
[ "$PRINT_ONLY" = 1 ] || mkdir -p "$P/checks/dryrun"
LOG="$P/eval_log.txt"
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
DC=(docker exec -u 1000:1000 -w /workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
DRV=/workspace/scripts/p6/run_onto_eval.py
log() { [ "$PRINT_ONLY" = 1 ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
show() { printf -- '--- command\n'; printf '%s\n' "$@"; }

# job|tag|config|training results.json or -|condition|eval seed|generation only (0/1)
JOBS=(
    "base_4bit|base_4bit|configs/p5b/eval_llama2_7b_base_4bit.json|-|corrected|1337|0"
    "p3_implication|p3_implication|configs/p3/eval_llama2_7b_implication_4bit.json|results/p3/3_implication_published_f01_1337/results.json|corrected|1337|0"
    "p3_all|p3_all|configs/p3/eval_llama2_7b_all_4bit.json|results/p3/3_all_published_f01_1337/results.json|corrected|1337|0"
    "p3_negation|p3_negation|configs/p3/eval_llama2_7b_negation_4bit.json|results/p3/3_negation_published_f01_1337/results.json|corrected|1337|0"
    "p4_implication_F1|p4_implication_F1|configs/p4/eval_llama2_7b_implication_F1_ep4_4bit.json|results/p4/4_implication_published_f01_1337_F1/results.json|corrected|1337|0"
    "p4_implication_F123467_r2|p4_implication_F123467_r2|configs/p4/eval_llama2_7b_implication_F123467_r2_ep4_4bit.json|results/p4/4_implication_published_f01_1337_F123467_r2/results.json|corrected|1337|0"
    "p4_all_F123467|p4_all_F123467|configs/p4/eval_llama2_7b_all_F123467_ep4_4bit.json|results/p4/4_all_published_f01_1337_F123467/results.json|corrected|1337|0"
    "p4_implication_ctrl1338|p4_implication_ctrl1338|configs/p4/eval_llama2_7b_implication_ctrl1338_ep4_4bit.json|results/p4/4_implication_published_f01_1338/results.json|corrected|1337|0"
    "implication_pub_1338|implication_pub_1338|configs/p5/eval_llama2_7b_implication_pub_1338_ep4_4bit.json|results/p5/5_implication_published_f01_1338_F123467/results.json|corrected|1337|0"
    "all_pub_1338|all_pub_1338|configs/p5/eval_llama2_7b_all_pub_1338_ep4_4bit.json|results/p5/5_all_published_f01_1338_F123467/results.json|corrected|1337|0"
    "implication_ren_LS_1337|implication_ren_LS_1337|configs/p5/eval_llama2_7b_implication_ren_LS_1337_ep4_4bit.json|results/p5/5_implication_renormalized_f01_1337_F123467_LS/results.json|corrected|1337|0"
    "implication_ren_LS_1338|implication_ren_LS_1338|configs/p5/eval_llama2_7b_implication_ren_LS_1338_ep4_4bit.json|results/p5/5_implication_renormalized_f01_1338_F123467_LS/results.json|corrected|1337|0"
    "all_ren_LS_1337|all_ren_LS_1337|configs/p5/eval_llama2_7b_all_ren_LS_1337_ep4_4bit.json|results/p5/5_all_renormalized_f01_1337_F123467_LS/results.json|corrected|1337|0"
    "all_ren_LS_1338|all_ren_LS_1338|configs/p5/eval_llama2_7b_all_ren_LS_1338_ep4_4bit.json|results/p5/5_all_renormalized_f01_1338_F123467_LS/results.json|corrected|1337|0"
    "implication_ren_EPS_1337|implication_ren_EPS_1337|configs/p5/eval_llama2_7b_implication_ren_EPS_1337_ep4_4bit.json|results/p5/5_implication_renormalized_f01_1337_F123467_EPS/results.json|corrected|1337|0"
    "implication_ren_LS_1337_lr1p5e-4|implication_ren_LS_1337_lr1p5e-4|configs/p5/eval_llama2_7b_implication_ren_LS_1337_lr1p5e-4_ep4_4bit.json|results/p5/5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4/results.json|corrected|1337|0"
    "p3_implication_released|p3_implication|configs/p3/eval_llama2_7b_implication_4bit.json|results/p3/3_implication_published_f01_1337/results.json|released|1337|1"
    "p3_all_released|p3_all|configs/p3/eval_llama2_7b_all_4bit.json|results/p3/3_all_published_f01_1337/results.json|released|1337|1"
    "p3_negation_released|p3_negation|configs/p3/eval_llama2_7b_negation_4bit.json|results/p3/3_negation_published_f01_1337/results.json|released|1337|1"
    "base_4bit_s1338|base_4bit|configs/p5b/eval_llama2_7b_base_4bit.json|-|corrected|1338|1"
    "p4_all_F123467_s1338|p4_all_F123467|configs/p4/eval_llama2_7b_all_F123467_ep4_4bit.json|results/p4/4_all_published_f01_1337_F123467/results.json|corrected|1338|1"
)

args_of() {  # args_of <row> <out>: the driver arguments of one job
    local job tag cfg tr cond seed gonly
    IFS='|' read -r job tag cfg tr cond seed gonly <<< "$1"
    A=("$DRV" --tag "$job" --config "$cfg" --condition "$cond" --eval-seed "$seed" --formats 0 1 --out-dir "$2")
    [ "$tr" = - ] || A+=(--train-results "$tr")
    [ "$gonly" = 0 ] || A+=(--generation-only)
}

run_job() {  # run_job <row>
    local job="${1%%|*}"
    local out="$P/$job"
    args_of "$1" "$out"
    local cmd=("${DX[@]}" "${A[@]}")
    if [ "$PRINT_ONLY" = 1 ]; then show "${cmd[@]}"; return 0; fi
    mkdir -p "$out"
    log "start $out git $H"
    "${cmd[@]}" > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end $out exit=$st"
    return "$st"
}

case "$MODE" in
dryrun)
    for row in "${JOBS[@]}"; do
        job="${row%%|*}"
        args_of "$row" "$P/checks/dryrun/$job"
        cmd=("${DC[@]}" "${A[@]}" --dry-run)
        if [ "$PRINT_ONLY" = 1 ]; then show "${cmd[@]}"; continue; fi
        log "start dryrun $job git $H"
        "${cmd[@]}" > "$P/checks/dryrun/$job.txt" 2>&1
        st=$?
        echo "exit=$st" >> "$P/checks/dryrun/$job.txt"
        log "end dryrun $job exit=$st"
        [ "$st" -eq 0 ] || exit "$st"
    done
    log "dryrun: done"
    ;;
first)
    run_job "${JOBS[0]}" || exit $?
    log "first: done"
    ;;
rest)
    FROM="${FROM:-}"
    started=1
    if [ -n "$FROM" ]; then
        started=0
        found=0
        for row in "${JOBS[@]:1}"; do [ "${row%%|*}" = "$FROM" ] && found=1; done
        if [ "$found" -eq 0 ]; then echo "unknown FROM job: $FROM" >&2; exit 2; fi
        log "rest: resumed from $FROM"
    fi
    for row in "${JOBS[@]:1}"; do
        job="${row%%|*}"
        if [ "$started" -eq 0 ] && [ "$job" = "$FROM" ]; then started=1; fi
        [ "$started" -eq 1 ] || continue
        run_job "$row" || exit $?
    done
    log "rest: done"
    ;;
esac
