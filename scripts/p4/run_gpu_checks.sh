#!/usr/bin/env bash
# Phase 4 GPU checks before training (verification 4.1, D27 d), run on the Spark host inside tmux
# from the main clone. One GPU process at a time; every step appends UTC start and end lines to
# results/p4/checks/gpu_checks_log.txt, so the GPU time is read from that file.
#
#   scripts/p4/run_gpu_checks.sh observer   step 1: the Phase 3 F-IMP epoch-4 checkpoint, calibration
#                                           split, format 0, Path B, seed 1337, as 3.3-implication ran
#                                           it, plus --log-gen-tokens; then the outputs log is compared
#                                           byte for byte with the committed Phase 3 log (cmp, sha256).
#                                           Exit 0 only if the run exits 0 and the logs are identical.
#   scripts/p4/run_gpu_checks.sh observer_super  the same recorder rerun for the two Phase 3 SUPER
#                                           checkpoints, calibration format 0: epoch 4 (3.3-all) and
#                                           epoch 3 (3.3-all-ep3); each must reproduce its committed log
#   scripts/p4/run_gpu_checks.sh observer_imp_ep3  the same recorder rerun for the Phase 3 F-IMP epoch-3
#                                           checkpoint, calibration formats 0 and 1 (3.3-implication-ep3;
#                                           D27 k). Stops at the first log that is not identical and
#                                           keeps the output.
#   scripts/p4/run_gpu_checks.sh observer_imp_ep3_after_run2  waits (in a second tmux window, polling
#                                           results/p4/eval_log.txt every 30 s, no GPU use) until the
#                                           evaluation set of run 2 (tag implication_F123467_r2) is marked done, then runs
#                                           observer_imp_ep3; runs nothing if run 2 or a job of its
#                                           evaluation set ends with a non-zero exit
#   scripts/p4/run_gpu_checks.sh f2         step 2: scripts/p4/f2_sanity.py
#   scripts/p4/run_gpu_checks.sh smokes     step 3: three smoke runs through scripts/p4/run_train.sh
#                                           (--smoke-batches 3), stopping at the first non-zero exit
#   scripts/p4/run_gpu_checks.sh smoke_f1_r2  the F1-only smoke run again as smoke_r2_... after the
#                                           smoke cut was changed to draw the training batches when the
#                                           trainer iterates them (same first batches as a full run)
#   scripts/p4/run_gpu_checks.sh probe      scripts/p4/forward_readout_probe.py (forward-only readout
#                                           probe on the Phase 3 checkpoints)
#   scripts/p4/run_gpu_checks.sh probe2     the probe again after the batch rebuild was corrected (loader
#                                           iterated through the trainer's tqdm), into forward_probe_r2
#   scripts/p4/run_gpu_checks.sh probe_epoch0  the probe on the first 3 batches of epoch 0, base model only:
#                                           its batch-0 loss must equal the Phase 3 run's logged first
#                                           loss if the trainer saw the rebuilt batch (LoRA B is zero)
#   scripts/p4/run_gpu_checks.sh smoke_nofix  the Phase 3 training command for F-IMP with no Phase 4 flag
#                                           except --smoke-batches 3 (run id smoke_nofix_...): its three
#                                           batch losses must equal the first three of the Phase 3 run
#   scripts/p4/run_gpu_checks.sh diag       probe_epoch0, then smoke_nofix
#   scripts/p4/run_gpu_checks.sh all        the three steps in order; a failed step stops the chain
#
# docker exec flags: -u 1000:1000 host UID (D6); -w /workspace repo root; HF_HUB_OFFLINE=1 and
# HF_DATASETS_OFFLINE=1 forbid Hub access; TQDM_MININTERVAL=30 progress bars at most every 30 s;
# LOCO_CODE_GIT_HASH the host commit; scripts/upstream_env.sh the D12 wrapper.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p results/p4/checks
LOG=results/p4/checks/gpu_checks_log.txt
H="$(git rev-parse HEAD)$(git diff --quiet HEAD -- src scripts tests || echo -dirty)"
DX=(docker exec -u 1000:1000 -w /workspace -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TQDM_MININTERVAL=30 -e "LOCO_CODE_GIT_HASH=$H" loco /workspace/scripts/upstream_env.sh python)
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }

# observer_run <config> <variant> <out dir> <committed Phase 3 log (.gz)> <reference note> [format, default 0]
observer_run() {
    local cfg="$1" variant="$2" out="$3" ref="$4" note="$5" k="${6:-0}"
    mkdir -p "$out"
    log "start observer $out git $H"
    "${DX[@]}" /workspace/scripts/v10/run_released_eval.py --config "$cfg" \
        --checkpoint-load peft-state-dict --gen-pad-from-tokenizer --formats "$k" --splits calibration --log-gen-tokens \
        --check 4.1-observer --phase 4 --variant "$variant" --out-dir "$out" > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end observer $out exit=$st"
    [ "$st" -eq 0 ] || return "$st"
    {
        echo "new log: $out/outputs_calibration_f${k}.log"
        echo "reference: $ref ($note)"
        echo "new sha256: $(sha256sum < "$out/outputs_calibration_f${k}.log" | cut -d' ' -f1)"
        echo "reference sha256 (gunzipped): $(zcat "$ref" | sha256sum | cut -d' ' -f1)"
        echo "new lines: $(wc -l < "$out/outputs_calibration_f${k}.log"); reference lines: $(zcat "$ref" | wc -l)"
        if cmp <(zcat "$ref") "$out/outputs_calibration_f${k}.log"; then echo "result: IDENTICAL"; else echo "result: DIFFERENT"; fi
    } > "$out/identity.txt" 2>&1
    log "identity: $(tail -1 "$out/identity.txt")"
    grep -q '^result: IDENTICAL$' "$out/identity.txt"
}

observer() {
    observer_run configs/p3/eval_llama2_7b_implication_4bit.json implication \
        results/p4/observer_check/implication_ep4_4bit_f0_cal_s1337 \
        results/p3/implication/4bit_f0_s1337/outputs_calibration_f0.log.gz "Phase 3, verification 3.3-implication, Path B"
}

observer_super() {
    observer_run configs/p3/eval_llama2_7b_all_4bit.json all \
        results/p4/observer_check/all_ep4_4bit_f0_cal_s1337 \
        results/p3/all/4bit_f0_s1337/outputs_calibration_f0.log.gz "Phase 3, verification 3.3-all, Path B" || return $?
    observer_run configs/p3/eval_llama2_7b_all_ep3_4bit.json all \
        results/p4/observer_check/all_ep3_4bit_f0_cal_s1337 \
        results/p3/all_ep3/4bit_f0_s1337/outputs_calibration_f0.log.gz "Phase 3, verification 3.3-all-ep3, Path B"
}

observer_imp_ep3() {
    local k
    for k in 0 1; do
        observer_run configs/p3/eval_llama2_7b_implication_ep3_4bit.json implication \
            "results/p4/observer_check/implication_ep3_4bit_f${k}_cal_s1337" \
            "results/p3/implication_ep3/4bit_f${k}_s1337/outputs_calibration_f${k}.log.gz" "Phase 3, verification 3.3-implication-ep3, Path B" "$k" || return $?
    done
}

# after_eval_set <tag>: return 0 once results/p4/eval_log.txt marks the evaluation set of <tag> done;
# return 1 if the training run or a job of the set ended with a non-zero exit.
after_eval_set() {
    local tag="$1"
    local run="results/p4/4_${tag%%_*}_published_f01_1337_${tag#*_}/run.txt"
    log "waiting for the evaluation set of $tag"
    while true; do
        if grep -q "$tag: evaluation set done" results/p4/eval_log.txt 2>/dev/null; then return 0; fi
        if grep -q '^== exit=[1-9]' "$run" 2>/dev/null || grep -q "end results/p4/${tag}[_/].* exit=[1-9]" results/p4/eval_log.txt 2>/dev/null; then
            log "$tag did not finish with exit 0; nothing run"
            return 1
        fi
        sleep 30
    done
}

f2() {
    log "start f2 git $H"
    "${DX[@]}" /workspace/scripts/p4/f2_sanity.py --out results/p4/checks/f2_sanity.json > results/p4/checks/f2_sanity_stdout.txt 2>&1
    local st=$?
    echo "exit=$st" >> results/p4/checks/f2_sanity_stdout.txt
    log "end f2 exit=$st"
    return "$st"
}

smokes() {
    local spec
    for spec in "implication f1" "implication all" "all all"; do
        log "start smoke $spec git $H"
        # shellcheck disable=SC2086
        scripts/p4/run_train.sh $spec --smoke-batches 3
        local st=$?
        log "end smoke $spec exit=$st"
        [ "$st" -eq 0 ] || return "$st"
    done
}

smoke_f1_r2() {
    log "start smoke_r2 implication f1 git $H"
    SMOKE_PREFIX=smoke_r2_ scripts/p4/run_train.sh implication f1 --smoke-batches 3
    local st=$?
    log "end smoke_r2 implication f1 exit=$st"
    return "$st"
}

probe() {
    local out="${PROBE_OUT:-results/p4/checks/forward_probe}"
    mkdir -p "$out"
    log "start probe git $H"
    "${DX[@]}" /workspace/scripts/p4/forward_readout_probe.py --out-dir "$out" > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end probe exit=$st"
    return "$st"
}

probe_epoch0() {
    local out=results/p4/checks/forward_probe_epoch0
    mkdir -p "$out"
    log "start probe_epoch0 git $H"
    "${DX[@]}" /workspace/scripts/p4/forward_readout_probe.py --out-dir "$out" --epoch 0 --n-batches 3 --adapters base > "$out/run.txt" 2>&1
    local st=$?
    echo "exit=$st" >> "$out/run.txt"
    log "end probe_epoch0 exit=$st"
    return "$st"
}

smoke_nofix() {
    local id=smoke_nofix_3_implication_published_f01_1337
    local out=results/p4/$id
    mkdir -p "$out" "checkpoints/$id"
    log "start smoke_nofix git $H"
    echo "== start $(date -u +%Y-%m-%dT%H:%M:%SZ) git $H run_id $id" >> "$out/run.txt"
    "${DX[@]}" /workspace/scripts/p3/train_released.py --config configs/repro/train_llama2_7b_implication.json \
        --gen-pad-from-tokenizer --smoke-batches 3 --run-id "$id" --out-dir "$out" >> "$out/run.txt" 2>&1
    local st=$?
    echo "== exit=$st $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$out/run.txt"
    log "end smoke_nofix exit=$st"
    return "$st"
}

case "${1:-}" in
    observer) observer ;;
    probe) probe ;;
    probe2) PROBE_OUT=results/p4/checks/forward_probe_r2 probe ;;
    smoke_nofix) smoke_nofix ;;
    diag) probe_epoch0 && smoke_nofix ;;
    probe_epoch0) probe_epoch0 ;;
    smoke_f1_r2) smoke_f1_r2 ;;
    followup) observer_super && smoke_f1_r2 ;;
    observer_super) observer_super ;;
    observer_imp_ep3) observer_imp_ep3 ;;
    observer_imp_ep3_after_run2) after_eval_set implication_F123467_r2 && observer_imp_ep3 ;;
    f2) f2 ;;
    smokes) smokes ;;
    all) observer && f2 && smokes ;;
    *) echo "usage: $0 <observer|observer_super|observer_imp_ep3|observer_imp_ep3_after_run2|f2|smokes|smoke_f1_r2|followup|probe|probe2|probe_epoch0|smoke_nofix|diag|all>" >&2; exit 2 ;;
esac
st=$?
log "done ${1:-} exit=$st"
exit "$st"
