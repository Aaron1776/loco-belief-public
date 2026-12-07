"""V11 probe: does building the model consume Python's global random state? (for P2-core, V11)

Replays upstream run.py's order: module imports first (run.py top level; wandb skipped, not
installed, D8), then inside main(): torch.manual_seed(1337), random.seed(1337), QA(...) with
quantization, which runs tokenizer, 4-bit from_pretrained, prepare_model_for_kbit_training,
get_peft_model. Then ConstraintManager(), AdamW(model.parameters()), model.to(rank), as run.py
does before the Trainer. Hashes of random.getstate() and torch.get_rng_state() are recorded
after each step.

While the wrapped model is loaded, runs V6 readout (b) on batch 0, format 0, antecedent list
and writes results/v11_probe/wrapper_batch.csv, so V6 can bound the effect of loading without
the wrapper (method choice 1). That batch is built after all hashes are taken.
"""
import csv
import hashlib
import random

from . import common as C


def _h_py():
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()


def _h_torch():
    import torch

    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


def run():
    C.ensure_paths()
    # run.py top-level imports, same order (wandb omitted)
    import torch
    from torch.optim import AdamW
    from utils.constraints import ConstraintManager
    from models.loco.model import QA
    from models.loco.trainer import DEFAULT_CONFIG

    timer = C.Timer()
    steps = []

    def mark(name):
        steps.append({"after": name, "python_random_sha256": _h_py(), "torch_cpu_rng_sha256": _h_torch()})
        print(f"[probe] {name}: py={steps[-1]['python_random_sha256'][:16]} torch={steps[-1]['torch_cpu_rng_sha256'][:16]}")

    torch.manual_seed(C.SEED)
    random.seed(C.SEED)
    mark("seed (torch.manual_seed then random.seed, as run.py main)")
    torch.cuda.reset_peak_memory_stats()
    qa = QA(
        quantization=True,
        model_hf_name=C.MODEL_ID,
        factuality=DEFAULT_CONFIG["factuality"],
        use_table_truth=DEFAULT_CONFIG["use_table_truth"],
        gpu_id=0,
    )
    mark("QA() (tokenizer, 4-bit from_pretrained, prepare_model_for_kbit_training, get_peft_model)")
    ConstraintManager()
    AdamW(qa.parameters(), lr=3e-4)
    mark("ConstraintManager() and AdamW(model.parameters())")
    to_error = None
    try:
        qa.to(0)
    except Exception as e:  # noqa: BLE001  (record, do not stop the probe)
        to_error = repr(e)
    mark("model.to(0)")
    first_random = random.random()
    fresh = random.Random(C.SEED).random()
    load_s = timer.s()

    # which snapshot did the hub id resolve to (offline)?
    resolved = C.snapshot_path()
    upstream_path = getattr(qa.model, "name_or_path", None) or getattr(getattr(qa.model, "config", None), "_name_or_path", None)

    # ---- wrapper batch for V6 (after all hashes)
    from .padding import readout_rows

    _, batches = C.constraint_batches()
    prompts = C.format_prompts(batches[0]["antecedent"], 0)
    tok = qa.tokenizer
    aff = C.label_ids(tok, 0)["label"]
    qa.model.eval()
    rows = readout_rows(qa.model, tok, prompts, aff)
    d = C.out_dir("v11_probe")
    with open(d / "wrapper_batch.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "n_pad", "p_b", "p_b_fp32", "p_a", "prompt"])
        for i, r in enumerate(rows):
            w.writerow([i, r["n_pad"], repr(r["p_b"]), repr(r["p_b_fp32"]), repr(r["p_a"]), prompts[i]])
    print(f"[write] {d / 'wrapper_batch.csv'}")

    with torch.no_grad():
        enc = tok(prompts[:1], return_tensors="pt").to(0)
        logits_dtype = str(qa.model(input_ids=enc.input_ids).logits.dtype)

    rec = C.base_record("V11-probe", "p2-readout-v11-rng-probe")
    rec.update({
        "readout": None,
        "steps": steps,
        "python_random_unchanged_by_QA": steps[0]["python_random_sha256"] == steps[1]["python_random_sha256"],
        "python_random_unchanged_through_model_to": steps[0]["python_random_sha256"] == steps[-1]["python_random_sha256"],
        "torch_rng_unchanged_by_QA": steps[0]["torch_cpu_rng_sha256"] == steps[1]["torch_cpu_rng_sha256"],
        "first_random_random_after": first_random,
        "first_random_random_fresh_seed_1337": fresh,
        "resolved_snapshot": resolved,
        "upstream_model_name_or_path": upstream_path,
        "model_to_error": to_error,
        "hf_hub_offline": __import__("os").environ.get("HF_HUB_OFFLINE"),
        "wrapped_model_class": type(qa.model).__name__,
        "wrapped_logits_dtype": logits_dtype,
        "load_s": load_s,
        "wrapper_batch": {"path": "results/v11_probe/wrapper_batch.csv", "batch": "batch 0, format 0, antecedent", "n": len(rows),
                          "readout": "V6(b): true last token with attention mask"},
    })
    rec["wall_time_s"] = timer.s()
    rec["peak_mem_gb"] = C.peak_mem_gb()
    C.write_json(d / "rng_probe.json", rec)
    return rec
