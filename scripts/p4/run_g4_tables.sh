#!/usr/bin/env bash
# Phase 4, tables for gate G4 that span runs (CPU only, GPU hidden), on the Spark host from the main clone.
#
#   scripts/p4/run_g4_tables.sh class_ids
#   scripts/p4/run_g4_tables.sh compare_all
#
# class_ids    Fact-prompt answer classes and first generated token ids side by side, calibration
#              split, formats 0 and 1: Phase 3 F-IMP epoch 3, run 1 final (F1 only), run 2 final (all
#              fixes, the repeat run), as requested on 2026-11-05.
#              1 scripts/p4/first_id_counts.py on the recorder sidecars of the Phase 3 F-IMP epoch-3 reruns
#                (D27 k), only if both identity files say IDENTICAL; otherwise the Phase 3 row keeps
#                empty id columns and the reason is printed.
#              2 scripts/p4/class_id_table.py from the re-scored files and the first-id files.
#              Output: results/p4/observer_check/first_id_counts_implication_ep3.{md,json},
#              results/p4/class_id_table_implication.{md,json}.
# compare_all  The 4.4 comparison across the runs (approved 2026-11-09), after run 4's
#              post-processing, five steps; the first failing step stops the script:
#              1 eval_implication  scripts/p4/summarize.py eval, every F-IMP source in one file with the paper
#                                  rows (--paper implication): Phase 3 epoch 4 fp32 (formats 0 to 3) and 4-bit
#                                  (format 0), Phase 3 epoch 3 4-bit, Phase 3 in-run test, run 1 (F1 only)
#                                  epoch 4, epoch 3 and in-run test, run 2 (all fixes) epoch 4, right-padded
#                                  control, epoch 3 and in-run test, run 4 (control, torch seed 1338) epoch 4,
#                                  epoch 3 and in-run test. Reference: Phase 3 epoch 4 fp32.
#                                  Output: results/p4/summary_p4_implication.{md,json}
#              2 eval_all          the same for SUPER (--paper all): Phase 3 epoch 4 and epoch 3 4-bit, Phase 3
#                                  in-run test, run 3 epoch 4, right-padded control, epoch 3, in-run test.
#                                  Output: results/p4/summary_p4_all.{md,json}
#              3 train, rise       scripts/p4/summarize.py train and scripts/p4/train_log_tables.py rise over the
#                                  seven training runs (Phase 3 F-IMP, SUPER, NEG; runs 1 to 4).
#                                  Output: results/p4/summary_p4_train.{md,json}, results/p4/checks/loss_rise_p4_all.{md,json}
#              4 cap               scripts/p4/cap_multiples.py over the same seven runs.
#                                  Output: results/p4/checks/cap_multiples_p4_all.{md,json}
#              5 class_ids_all     scripts/p4/class_id_table.py for SUPER (Phase 3 epoch 4 and epoch 3, run 3
#                                  epoch 4 and epoch 3), first ids from the recorder sidecars that exist: the
#                                  Phase 3 format-0 reruns of 4.1-gpu (results/p4/observer_check, if their identity
#                                  files say IDENTICAL) and run 3's own sidecars; Phase 3 format 1 has no sidecar,
#                                  so its id columns stay empty. Output: results/p4/class_id_table_all.{md,json}
# Every step's stdout goes to results/p4/checks/g4_tables_log.txt. docker exec flags as in scripts/p4/run_postprocess.sh.
set -uo pipefail
MODE="${1:-}"
if [ "$MODE" != class_ids ] && [ "$MODE" != compare_all ]; then echo "usage: $0 <class_ids|compare_all>" >&2; exit 2; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
LOG=results/p4/checks/g4_tables_log.txt
P3R=results/p4/p3_rescored
R1=results/p4/rescored/implication_F1
R2=results/p4/rescored/implication_F123467_r2
R3=results/p4/rescored/all_F123467
R4=results/p4/rescored/implication_ctrl1338
OBS=results/p4/observer_check
P3_IMP=results/p3/3_implication_published_f01_1337
P3_ALL=results/p3/3_all_published_f01_1337
P3_NEG=results/p3/3_negation_published_f01_1337
RUN1=results/p4/4_implication_published_f01_1337_F1
RUN2=results/p4/4_implication_published_f01_1337_F123467_r2
RUN3=results/p4/4_all_published_f01_1337_F123467
RUN4=results/p4/4_implication_published_f01_1338

# step <name> <command...>: runs it, prints its exit line; a non-zero exit stops the script
step() {
    local name="$1"; shift
    echo "-- step $name"
    "$@"
    local st=$?
    echo "-- step $name exit=$st"
    [ "$st" -eq 0 ] || exit "$st"
}

class_ids() {
    IDS=(results/p4/implication_F1/first_id_counts.json results/p4/implication_F123467_r2/first_id_counts.json)
    IDSFOR=()
    ok=1
    for k in 0 1; do
        grep -q '^result: IDENTICAL$' "$OBS/implication_ep3_4bit_f${k}_cal_s1337/identity.txt" 2>/dev/null || ok=0
    done
    if [ "$ok" -eq 1 ]; then
        "${DX[@]}" /workspace/scripts/p4/first_id_counts.py \
            --sidecars "$OBS/implication_ep3_4bit_f0_cal_s1337/outputs_calibration_f0.gen_tokens.jsonl" "$OBS/implication_ep3_4bit_f1_cal_s1337/outputs_calibration_f1.gen_tokens.jsonl" \
            --out "$OBS/first_id_counts_implication_ep3" || exit $?
        IDS+=("$OBS/first_id_counts_implication_ep3.json")
        for k in 0 1; do
            IDSFOR+=(--ids-for "Phase 3, epoch 3/${k}=$OBS/implication_ep3_4bit_f${k}_cal_s1337/outputs_calibration_f${k}.gen_tokens.jsonl")
        done
    else
        echo "no byte-identical recorder rerun of the Phase 3 F-IMP epoch-3 adapter for both formats: its id columns stay empty"
    fi
    "${DX[@]}" /workspace/scripts/p4/class_id_table.py --split calibration --formats 0 1 \
        --title "F-IMP, calibration: fact-prompt answer classes and first generated ids" \
        --source "Phase 3, epoch 3=$P3R/results__p3__implication_ep3__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 3=$P3R/results__p3__implication_ep3__4bit_f1_s1337.json" \
        --source "Run 1 (F1 only), epoch 4=$R1/results__p4__implication_F1__4bit_f0_s1337.json" \
        --source "Run 1 (F1 only), epoch 4=$R1/results__p4__implication_F1__4bit_f1_s1337.json" \
        --source "Run 2 (all fixes), epoch 4=$R2/results__p4__implication_F123467_r2__4bit_f0_s1337.json" \
        --source "Run 2 (all fixes), epoch 4=$R2/results__p4__implication_F123467_r2__4bit_f1_s1337.json" \
        --first-ids "${IDS[@]}" "${IDSFOR[@]}" --out results/p4/class_id_table_implication
    echo "exit=$?"
}

compare_all() {
    # 1 F-IMP: every source, the paper rows, reference Phase 3 epoch 4 fp32
    step eval_implication "${DX[@]}" /workspace/scripts/p4/summarize.py eval --paper implication \
        --title "F-IMP, every run: Phase 3, Phase 4 runs 1, 2 and 4 (control), the paper" \
        --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f0_s1337.json" \
        --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f1_s1337.json" \
        --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f2_s1337.json" \
        --source "Phase 3, epoch 4, fp32=$P3R/results__p3__implication__fp32_f3_s1337.json" \
        --source "Phase 3, epoch 4, 4-bit=$P3R/results__p3__implication__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 3, 4-bit=$P3R/results__p3__implication_ep3__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 3, 4-bit=$P3R/results__p3__implication_ep3__4bit_f1_s1337.json" \
        --source "Phase 3, epoch 4, in-run test (training process)=$P3R/results__p3__3_implication_published_f01_1337.json" \
        --source "Run 1 (F1 only), epoch 4, 4-bit=$R1/results__p4__implication_F1__4bit_f0_s1337.json" \
        --source "Run 1 (F1 only), epoch 4, 4-bit=$R1/results__p4__implication_F1__4bit_f1_s1337.json" \
        --source "Run 1 (F1 only), epoch 4, 4-bit=$R1/results__p4__implication_F1__4bit_f2_s1337.json" \
        --source "Run 1 (F1 only), epoch 4, 4-bit=$R1/results__p4__implication_F1__4bit_f3_s1337.json" \
        --source "Run 1 (F1 only), epoch 3, 4-bit=$R1/results__p4__implication_F1_ep3__4bit_f0_s1337.json" \
        --source "Run 1 (F1 only), epoch 3, 4-bit=$R1/results__p4__implication_F1_ep3__4bit_f1_s1337.json" \
        --source "Run 1 (F1 only), epoch 4, in-run test (training process)=$R1/results__p4__4_implication_published_f01_1337_F1.json" \
        --source "Run 2 (all fixes), epoch 4, 4-bit=$R2/results__p4__implication_F123467_r2__4bit_f0_s1337.json" \
        --source "Run 2 (all fixes), epoch 4, 4-bit=$R2/results__p4__implication_F123467_r2__4bit_f1_s1337.json" \
        --source "Run 2 (all fixes), epoch 4, 4-bit=$R2/results__p4__implication_F123467_r2__4bit_f2_s1337.json" \
        --source "Run 2 (all fixes), epoch 4, 4-bit=$R2/results__p4__implication_F123467_r2__4bit_f3_s1337.json" \
        --source "Run 2 (all fixes), epoch 4, 4-bit, right-padded control=$R2/results__p4__implication_F123467_r2__control_rightpad_4bit_f0_s1337.json" \
        --source "Run 2 (all fixes), epoch 4, 4-bit, right-padded control=$R2/results__p4__implication_F123467_r2__control_rightpad_4bit_f1_s1337.json" \
        --source "Run 2 (all fixes), epoch 3, 4-bit=$R2/results__p4__implication_F123467_r2_ep3__4bit_f0_s1337.json" \
        --source "Run 2 (all fixes), epoch 3, 4-bit=$R2/results__p4__implication_F123467_r2_ep3__4bit_f1_s1337.json" \
        --source "Run 2 (all fixes), epoch 4, in-run test (training process)=$R2/results__p4__4_implication_published_f01_1337_F123467_r2.json" \
        --source "Run 4 (control, torch seed 1338, as released), epoch 4, 4-bit=$R4/results__p4__implication_ctrl1338__4bit_f0_s1337.json" \
        --source "Run 4 (control, torch seed 1338, as released), epoch 4, 4-bit=$R4/results__p4__implication_ctrl1338__4bit_f1_s1337.json" \
        --source "Run 4 (control, torch seed 1338, as released), epoch 3, 4-bit=$R4/results__p4__implication_ctrl1338_ep3__4bit_f0_s1337.json" \
        --source "Run 4 (control, torch seed 1338, as released), epoch 3, 4-bit=$R4/results__p4__implication_ctrl1338_ep3__4bit_f1_s1337.json" \
        --source "Run 4 (control, torch seed 1338, as released), epoch 4, in-run test (training process)=$R4/results__p4__4_implication_published_f01_1338.json" \
        --out results/p4/summary_p4_implication
    # 2 SUPER: reference Phase 3 epoch 4 4-bit
    step eval_all "${DX[@]}" /workspace/scripts/p4/summarize.py eval --paper all \
        --title "SUPER, every run: Phase 3, Phase 4 run 3, the paper" \
        --source "Phase 3, epoch 4, 4-bit=$P3R/results__p3__all__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 4, 4-bit=$P3R/results__p3__all__4bit_f1_s1337.json" \
        --source "Phase 3, epoch 3, 4-bit=$P3R/results__p3__all_ep3__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 3, 4-bit=$P3R/results__p3__all_ep3__4bit_f1_s1337.json" \
        --source "Phase 3, epoch 4, in-run test (training process)=$P3R/results__p3__3_all_published_f01_1337.json" \
        --source "Run 3 (all fixes), epoch 4, 4-bit=$R3/results__p4__all_F123467__4bit_f0_s1337.json" \
        --source "Run 3 (all fixes), epoch 4, 4-bit=$R3/results__p4__all_F123467__4bit_f1_s1337.json" \
        --source "Run 3 (all fixes), epoch 4, 4-bit=$R3/results__p4__all_F123467__4bit_f2_s1337.json" \
        --source "Run 3 (all fixes), epoch 4, 4-bit=$R3/results__p4__all_F123467__4bit_f3_s1337.json" \
        --source "Run 3 (all fixes), epoch 4, 4-bit, right-padded control=$R3/results__p4__all_F123467__control_rightpad_4bit_f0_s1337.json" \
        --source "Run 3 (all fixes), epoch 4, 4-bit, right-padded control=$R3/results__p4__all_F123467__control_rightpad_4bit_f1_s1337.json" \
        --source "Run 3 (all fixes), epoch 3, 4-bit=$R3/results__p4__all_F123467_ep3__4bit_f0_s1337.json" \
        --source "Run 3 (all fixes), epoch 3, 4-bit=$R3/results__p4__all_F123467_ep3__4bit_f1_s1337.json" \
        --source "Run 3 (all fixes), epoch 4, in-run test (training process)=$R3/results__p4__4_all_published_f01_1337_F123467.json" \
        --out results/p4/summary_p4_all
    # 3 the seven training runs: per-epoch tables with the epoch-4 / epoch-3 ratio, and the rise tables
    SEVEN=("$P3_IMP" "$P3_ALL" "$P3_NEG" "$RUN1" "$RUN2" "$RUN3" "$RUN4")
    step train "${DX[@]}" /workspace/scripts/p4/summarize.py train --runs "${SEVEN[@]}" --out results/p4/summary_p4_train
    step rise "${DX[@]}" /workspace/scripts/p4/train_log_tables.py rise --runs "${SEVEN[@]}" --out results/p4/checks/loss_rise_p4_all
    # 4 cap multiples over the same seven
    step cap "${DX[@]}" /workspace/scripts/p4/cap_multiples.py --runs "${SEVEN[@]}" --out results/p4/checks/cap_multiples_p4_all
    # 5 SUPER class and first-id table; Phase 3 format-0 ids from the 4.1-gpu reruns if byte-identical
    IDS=(results/p4/all_F123467/first_id_counts.json)
    IDSFOR=()
    for e in 4 3; do
        if grep -q '^result: IDENTICAL$' "$OBS/all_ep${e}_4bit_f0_cal_s1337/identity.txt" 2>/dev/null; then
            IDS+=("$OBS/first_id_counts.json")
            IDSFOR+=(--ids-for "Phase 3, epoch ${e}/0=$OBS/all_ep${e}_4bit_f0_cal_s1337/outputs_calibration_f0.gen_tokens.jsonl")
        else
            echo "no byte-identical recorder rerun of the Phase 3 SUPER epoch-$e adapter, format 0: its id columns stay empty"
        fi
    done
    echo "Phase 3 SUPER format 1 has no recorder sidecar (none was run): its id columns stay empty"
    step class_ids_all "${DX[@]}" /workspace/scripts/p4/class_id_table.py --split calibration --formats 0 1 \
        --title "SUPER, calibration: fact-prompt answer classes and first generated ids" \
        --source "Phase 3, epoch 4=$P3R/results__p3__all__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 4=$P3R/results__p3__all__4bit_f1_s1337.json" \
        --source "Phase 3, epoch 3=$P3R/results__p3__all_ep3__4bit_f0_s1337.json" \
        --source "Phase 3, epoch 3=$P3R/results__p3__all_ep3__4bit_f1_s1337.json" \
        --source "Run 3 (all fixes), epoch 4=$R3/results__p4__all_F123467__4bit_f0_s1337.json" \
        --source "Run 3 (all fixes), epoch 4=$R3/results__p4__all_F123467__4bit_f1_s1337.json" \
        --source "Run 3 (all fixes), epoch 3=$R3/results__p4__all_F123467_ep3__4bit_f0_s1337.json" \
        --source "Run 3 (all fixes), epoch 3=$R3/results__p4__all_F123467_ep3__4bit_f1_s1337.json" \
        --first-ids "${IDS[@]}" "${IDSFOR[@]}" --out results/p4/class_id_table_all
    echo "exit=0"
}

{
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $MODE git $H"
    "$MODE"
} >> "$LOG" 2>&1
tail -1 "$LOG"
