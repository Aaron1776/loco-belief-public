#!/usr/bin/env bash
# Phase 5 (5.4; D30): the comparison across the Phase 5 runs and the Phase 4 published seed-1337 cells,
# CPU only (GPU hidden), on the Spark host from the main clone, after every tag's post-processing.
#
#   scripts/p5/run_g5_tables.sh
#
# Tags whose post-processing is not done (no results/p5/rescored/<tag>/) are left out and named in
# the log, so the script can also be run on a partial set. Steps; the first failing step stops it:
#   eval_implication  scripts/p4/summarize.py eval --paper implication: Phase 4 run 2 (published, seed
#                     1337; reference) epochs 4 and 3, every F-IMP Phase 5 tag epochs 4 and 3, the
#                     always-true baseline. Output results/p5/summary_p5_implication.{md,json}
#   eval_all          the same for SUPER with Phase 4 run 3. Output results/p5/summary_p5_all.{md,json}
#   cells             scripts/p5/summarize.py cells: per cell, seeds 1337 and 1338 and the two-seed range
#                     under both scorers, F4 classes, always-true, paper, V8. Output results/p5/summary_p5_cells
#   spread            scripts/p5/spread.py over every final and epoch-3 checkpoint above and the
#                     always-true baseline. Output results/p5/spread_p5
#   train, rise, cap  scripts/p4/summarize.py train, scripts/p4/train_log_tables.py rise,
#                     scripts/p4/cap_multiples.py over Phase 4 runs 2, 3, the D28 control and every Phase 5
#                     run; one sentence is appended to the cap table naming the log-space runs.
#                     Output results/p5/summary_p5_train, results/p5/checks/loss_rise_p5_all, cap_multiples_p5_all
#   class_ids         scripts/p4/class_id_table.py, calibration formats 0 and 1, final checkpoints of the
#                     Phase 4 cells and the Phase 5 tags, first ids from each tag's first_id_counts.json.
#                     Output results/p5/class_id_table_p5
# Every step's output goes to results/p5/checks/g5_tables_log.txt. docker exec flags as in
# scripts/p5/run_postprocess.sh.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
DP=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco python)
P=results/p5
mkdir -p "$P/checks"
LOG="$P/checks/g5_tables_log.txt"
AT="$P/always_true/always_true.json"
R2=results/p4/rescored/implication_F123467_r2
R3=results/p4/rescored/all_F123467
RUN2=results/p4/4_implication_published_f01_1337_F123467_r2
RUN3=results/p4/4_all_published_f01_1337_F123467
CTL=results/p4/4_implication_published_f01_1338

# tag|variant|condition|seed|run id|log-space
TAGS=(
    "implication_pub_1338|implication|published|1338|5_implication_published_f01_1338_F123467|0"
    "implication_ren_LS_1337|implication|renormalized, log-space count|1337|5_implication_renormalized_f01_1337_F123467_LS|1"
    "implication_ren_LS_1338|implication|renormalized, log-space count|1338|5_implication_renormalized_f01_1338_F123467_LS|1"
    "implication_ren_EPS_1337|implication|renormalized, EPS count (single-factor check)|1337|5_implication_renormalized_f01_1337_F123467_EPS|0"
    "implication_ren_LS_1337_lr1p5e-4|implication|renormalized, log-space count, lr 1.5e-4|1337|5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4|1"
    "all_pub_1338|all|published|1338|5_all_published_f01_1338_F123467|0"
    "all_ren_LS_1337|all|renormalized, log-space count|1337|5_all_renormalized_f01_1337_F123467_LS|1"
    "all_ren_LS_1338|all|renormalized, log-space count|1338|5_all_renormalized_f01_1338_F123467_LS|1"
)

step() {
    local name="$1"; shift
    { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $name git $H"; "$@"; } >> "$LOG" 2>&1
    local st=$?
    echo "exit=$st" >> "$LOG"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $name exit=$st"
    return "$st"
}
# files <rescored dir> <tag> <epoch>: the re-scored files of one checkpoint of a tag, formats in order
files() {
    local dir="$1" tag="$2" ep="$3" sfx=""
    [ "$ep" = 3 ] && sfx="_ep3"
    local ph="p5"; case "$dir" in results/p4/*) ph="p4" ;; esac
    for k in 0 1 2 3; do
        local f="$dir/results__${ph}__${tag}${sfx}__4bit_f${k}_s1337.json"
        [ -f "$f" ] && echo "$f"
    done
}

EVAL_IMP=(); EVAL_ALL=(); CELLS=(); SPREAD=(); RUNS=("$RUN2" "$RUN3" "$CTL"); LSRUNS=(); CLS_IMP=(); CLS_ALL=(); IDS=()
for ep in 4 3; do
    for f in $(files "$R2" implication_F123467_r2 "$ep"); do
        EVAL_IMP+=(--source "Phase 4 run 2, published, seed 1337, epoch $ep=$f"); CELLS+=(--source "implication|published|1337|$ep=$f")
        SPREAD+=(--source "implication, published, seed 1337, epoch $ep=$f")
        [ "$ep" = 4 ] && CLS_IMP+=(--source "Phase 4 run 2, published, seed 1337=$f")
    done
    for f in $(files "$R3" all_F123467 "$ep"); do
        EVAL_ALL+=(--source "Phase 4 run 3, published, seed 1337, epoch $ep=$f"); CELLS+=(--source "all|published|1337|$ep=$f")
        SPREAD+=(--source "all, published, seed 1337, epoch $ep=$f")
        [ "$ep" = 4 ] && CLS_ALL+=(--source "Phase 4 run 3, published, seed 1337=$f")
    done
done
IDS+=(results/p4/implication_F123467_r2/first_id_counts.json results/p4/all_F123467/first_id_counts.json)
for spec in "${TAGS[@]}"; do
    IFS='|' read -r tag variant cond seed rid ls <<< "$spec"
    if [ ! -d "$P/rescored/$tag" ]; then echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $tag: no post-processing yet, left out" | tee -a "$LOG"; continue; fi
    RUNS+=("$P/$rid")
    [ "$ls" = 1 ] && LSRUNS+=("$rid")
    [ -f "$P/$tag/first_id_counts.json" ] && IDS+=("$P/$tag/first_id_counts.json")
    for ep in 4 3; do
        for f in $(files "$P/rescored/$tag" "$tag" "$ep"); do
            if [ "$variant" = implication ]; then EVAL_IMP+=(--source "$cond, seed $seed, epoch $ep=$f"); else EVAL_ALL+=(--source "$cond, seed $seed, epoch $ep=$f"); fi
            CELLS+=(--source "$variant|$cond|$seed|$ep=$f")
            SPREAD+=(--source "$variant, $cond, seed $seed, epoch $ep=$f")
            if [ "$ep" = 4 ]; then
                if [ "$variant" = implication ]; then CLS_IMP+=(--source "$cond, seed $seed=$f"); else CLS_ALL+=(--source "$cond, seed $seed=$f"); fi
            fi
        done
    done
done
EVAL_IMP+=(--source "always true=$AT"); EVAL_ALL+=(--source "always true=$AT"); SPREAD+=(--source "always true=$AT")

step eval_implication "${DP[@]}" scripts/p4/summarize.py eval --title "F-IMP, Phase 5 readout comparison" "${EVAL_IMP[@]}" --paper implication --out "$P/summary_p5_implication" || exit $?
step eval_all "${DP[@]}" scripts/p4/summarize.py eval --title "SUPER, Phase 5 readout comparison" "${EVAL_ALL[@]}" --paper all --out "$P/summary_p5_all" || exit $?
step cells "${DP[@]}" scripts/p5/summarize.py cells "${CELLS[@]}" --always-true "$AT" --out "$P/summary_p5_cells" || exit $?
step spread "${DP[@]}" scripts/p5/spread.py "${SPREAD[@]}" --title "Cross-format spread, Phase 5 and the Phase 4 published cells" --out "$P/spread_p5" || exit $?
step train "${DX[@]}" /workspace/scripts/p4/summarize.py train --runs "${RUNS[@]}" --out "$P/summary_p5_train" || exit $?
step rise "${DX[@]}" /workspace/scripts/p4/train_log_tables.py rise --runs "${RUNS[@]}" --out "$P/checks/loss_rise_p5_all" || exit $?
step cap "${DP[@]}" scripts/p4/cap_multiples.py --runs "${RUNS[@]}" --out "$P/checks/cap_multiples_p5_all" || exit $?
if [ "${#LSRUNS[@]}" -gt 0 ]; then
    printf '\nThe runs %s use the log-space model count (--log-space-wmc), whose semantic loss has no EPS term, so no cap exists in that formulation; the table above applies the EPS cap rule unchanged.\n' "$(IFS=,; echo "${LSRUNS[*]}" | sed 's/,/, /g')" >> "$P/checks/cap_multiples_p5_all.md"
fi
step class_ids "${DX[@]}" /workspace/scripts/p4/class_id_table.py --split calibration --formats 0 1 "${CLS_IMP[@]}" "${CLS_ALL[@]}" \
    --first-ids "${IDS[@]}" --title "Fact-prompt answer classes and first generated ids, Phase 5 and the Phase 4 published cells" \
    --out "$P/class_id_table_p5" || exit $?
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) g5 tables done"
