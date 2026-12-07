#!/usr/bin/env bash
# P7 launcher (D38, D39): the two-label vocabulary readout runs on the Spark host, from the main clone.
#
#   scripts/p7/run_p7.sh <mode>
#
# SEED (environment, 1337 default or 1338; D41): the torch seed of the smokes, trainings, evaluations and
# post-processing (Python seed 1337 always, as scripts/p4/run_train.sh); tags <variant>_mass_<SEED>, run ids
# 7_<variant>_renormalized_f01_<SEED>_F123467_LS_M1. The default commands are those of the seed-1337 chain,
# byte for byte (tests/expectations/p7_launcher_commands_1337.txt).
#
# Modes:
#   gpucheck      GPU: scripts/p7/gpu_check.py (7.1-gpu bit check). Output results/p7/checks/gpu_check.{json,md}.
#   smoke         GPU: the two smoke runs, F-IMP then SUPER, weight 1, --smoke-batches 3 --log-grad-norm
#                 (scripts/p4/run_train.sh; run ids smoke_7_<variant>_renormalized_f01_1337_F123467_LS_M1).
#   train_imp     GPU: F-IMP training, PHASE=7 READOUT=renormalized LOG_SPACE=1 LABEL_MASS=1 run_train.sh implication all
#   train_all     GPU: the same for SUPER (all all)
#   eval_imp      GPU: implication_mass_1337: the BeliefBank set (scripts/p4/run_eval_set.sh, calibration only),
#                 then the P5b readings (scripts/p5b/run_prob_eval.py, results/p7/eval/<tag>/prob) and the Mondo set
#                 (scripts/p6/run_onto_eval.py, corrected condition, results/p7/eval/<tag>/mondo); stops at the first failure
#   eval_all      GPU: the same for all_mass_1337
#   post_imp, post_all  CPU (GPU hidden): scripts/p5/run_postprocess.sh <tag>, scripts/p7/train_parts.py and the 7.0
#                 table refreshed (scripts/p7/mass_tables.py)
#   compare       CPU (GPU hidden): the 7.4 table, scripts/p7/compare.py --require-complete, output results/p7/summary_p7
# The readings and Mondo jobs log "start <out>" and "end <out> exit=<n>" to results/p7/eval_log.txt, their output to
# <out>/run.txt. PRINT_ONLY=1 prints every command (the training and evaluation launchers in their own PRINT_ONLY
# form) and runs nothing. docker exec flags as scripts/p4/run_eval_set.sh.
set -uo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <gpucheck|smoke|train_imp|train_all|eval_imp|eval_all|post_imp|post_all|compare>" >&2; exit 2; fi
MODE="$1"
SEED="${SEED:-1337}"
case "$SEED" in 1337|1338) ;; *) echo "bad SEED: $SEED (1337 or 1338)" >&2; exit 2 ;; esac
PRINT_ONLY="${PRINT_ONLY:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
P=results/p7
[ "$PRINT_ONLY" = 1 ] || mkdir -p "$P/checks"
LOG="$P/eval_log.txt"
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
DP=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e "LOCO_CODE_GIT_HASH=$H" loco python)
P7ENV=(PHASE=7 READOUT=renormalized LOG_SPACE=1 LABEL_MASS=1 SEED="$SEED")
log() { [ "$PRINT_ONLY" = 1 ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
show() { printf -- '--- command\n'; printf '%s\n' "$@"; }

job() {  # job <out> <command...>
    local out="$1"; shift
    if [ "$PRINT_ONLY" = 1 ]; then show "$@"; return 0; fi
    mkdir -p "$out"
    log "start $out git $H"
    "$@" > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end $out exit=$st"
    return "$st"
}

tag_of() { case "$1" in imp) echo "implication_mass_$SEED" ;; all) echo "all_mass_$SEED" ;; esac; }
var_of() { case "$1" in imp) echo implication ;; all) echo all ;; esac; }
rid_of() { echo "7_$(var_of "$1")_renormalized_f01_${SEED}_F123467_LS_M1"; }

evaluate() {  # evaluate <imp|all>
    local tag rid cfg
    tag="$(tag_of "$1")"; rid="$(rid_of "$1")"; cfg="configs/p7/eval_llama2_7b_${tag}_ep4_4bit.json"
    PRINT_ONLY="$PRINT_ONLY" scripts/p4/run_eval_set.sh "$tag" || return $?
    job "$P/eval/$tag/prob" "${DX[@]}" /workspace/scripts/p5b/run_prob_eval.py --tag "$tag" --config "$cfg" --gen-run "$P/$tag" \
        --train-results "$P/$rid/results.json" --formats 0 1 --out-dir "$P/eval/$tag/prob" || return $?
    job "$P/eval/$tag/mondo" "${DX[@]}" /workspace/scripts/p6/run_onto_eval.py --tag "$tag" --config "$cfg" --condition corrected \
        --eval-seed 1337 --formats 0 1 --train-results "$P/$rid/results.json" --out-dir "$P/eval/$tag/mondo" || return $?
    log "$tag: P7 evaluation chain done"
}

post() {  # post <imp|all>
    local tag rid
    tag="$(tag_of "$1")"; rid="$(rid_of "$1")"
    if [ "$PRINT_ONLY" = 1 ]; then
        show scripts/p5/run_postprocess.sh "$tag"
    else
        scripts/p5/run_postprocess.sh "$tag" || return $?
    fi
    job "$P/$tag/post_p7" "${DP[@]}" scripts/p7/train_parts.py --runs "$P/$rid" --out "$P/$tag/train_parts" || return $?
    job "$P/checks/mass_tables_run" "${DP[@]}" scripts/p7/mass_tables.py --out "$P/mass_records" || return $?
}

case "$MODE" in
gpucheck) job "$P/checks/gpu_check_run" "${DX[@]}" /workspace/scripts/p7/gpu_check.py --out "$P/checks/gpu_check" ;;
smoke)
    for v in implication all; do
        env "${P7ENV[@]}" PRINT_ONLY="$PRINT_ONLY" scripts/p4/run_train.sh "$v" all --smoke-batches 3 --log-grad-norm || exit $?
    done
    ;;
train_imp) env "${P7ENV[@]}" PRINT_ONLY="$PRINT_ONLY" scripts/p4/run_train.sh implication all ;;
train_all) env "${P7ENV[@]}" PRINT_ONLY="$PRINT_ONLY" scripts/p4/run_train.sh all all ;;
eval_imp) evaluate imp ;;
eval_all) evaluate all ;;
post_imp) post imp ;;
post_all) post all ;;
compare) job "$P/checks/compare_run" "${DP[@]}" scripts/p7/compare.py --out "$P/summary_p7" --require-complete ;;
*) echo "bad mode: $MODE" >&2; exit 2 ;;
esac
