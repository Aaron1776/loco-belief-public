"""7.1-gpu (a few minutes): the label-mass readout against the renormalized readout on the first real
training batch (D39 b).

Setup as scripts/p5b/gpu_check.py (5b.1-gpu): torch.manual_seed(1337), random.seed(1337), upstream QA()
(4-bit, fresh adapter, B matrices zero, so the outputs are the base model's), AdamW, Trainer,
prepare_data(); the first batch of epoch 0 and its format rebuilt with the verified procedure of
scripts/p4/forward_readout_probe.py (Phase 4 run 2's recorded states; nothing is run if they are not
reached). For each of the four prompt lists with the drawn format's label, in eval mode without gradients:
  src/p7/mass_readout.mass_target_probs   one forward
  src/p5/readout.renormalized_target_probs  one forward
  src/fixes/f2_masked_readout.masked_target_probs and the same with the partner label (published readings)
torch.equal on p and on both log-probabilities of the pair; loco_log_mass against log(P(label) + P(partner))
from F2's full-vocabulary softmax (largest absolute difference); the median label-pair mass. Numbers only.
  scripts/upstream_env.sh python /workspace/scripts/p7/gpu_check.py --out results/p7/checks/gpu_check
"""
import argparse
import importlib.util
import json
import os
import random
import statistics
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.diagnostics.released_eval import apply_gen_pad, check_split, import_upstream_run  # noqa: E402
from src.fixes import f2_masked_readout as F2  # noqa: E402
from src.p5 import readout as RD  # noqa: E402
from src.p7 import mass_readout as MR  # noqa: E402

REF = "results/p4/4_implication_published_f01_1337_F123467_r2/results.json"
LISTS = ("antecedent", "consequent", "neg_antecedent", "neg_consequent")


def _probe():
    spec = importlib.util.spec_from_file_location("p4_probe", REPO / "scripts/p4/forward_readout_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/repro/train_llama2_7b_implication.json")
    args = ap.parse_args(argv)
    P = _probe()
    timer = C.Timer()
    C.ensure_paths()
    config = json.loads((REPO / args.config).read_text())
    config["lr_scheduler"] = False
    ref = json.loads((REPO / REF).read_text())
    _, stub = import_upstream_run()
    import torch
    from torch.optim import AdamW
    from utils.constraints import ConstraintManager
    from models.loco.model import QA
    from models.loco.prompts import FORMATS
    from models.loco.trainer import Trainer, DEFAULT_CONFIG
    from models.loco.trainer import tqdm as trainer_tqdm

    torch.manual_seed(C.SEED)
    random.seed(C.SEED)
    qa = QA(quantization=config["quantization"], model_hf_name=config["model"],
            factuality=DEFAULT_CONFIG["factuality"], use_table_truth=DEFAULT_CONFIG["use_table_truth"], gpu_id=0)
    gen_pad = apply_gen_pad(qa)
    optimizer = AdamW(qa.parameters(), lr=config["lr"])
    qa.to(0)
    trainer = Trainer(model=qa, lr=config["lr"], constraint_mg=ConstraintManager(), wandb=None,
                      checkpoints_path=str(REPO / "results/p7/checks/unused_checkpoints"), optimizer=optimizer, gpu_id=0,
                      config=config, run_parallel=False, val_interval=config["val_interval"])
    after_setup_ok = P.py_sha() == ref["runtime"]["py_random_state_sha256_after_setup"]
    data = trainer.prepare_data()
    split = check_split(data)
    rec = C.base_record("7.1-gpu", "7.1_gpu_check")
    rec.update({"phase": "7", "mode": "eval, torch.no_grad", "config_path": args.config, "reference_run": REF,
                "shims": {"S-wandb": stub, "S-gen-pad": {"applied": True, "pad_token_id_old_new": gen_pad}},
                "padding_side": qa.tokenizer.padding_side, "split_check": split,
                "python_state_after_setup_equals_recorded": after_setup_ok})
    batches, formats, report = P.rebuild_batches(torch, data, ref, 0, 1, trainer_tqdm)
    rec["input_reconstruction"] = report
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if batches is None or not split["all_equal"] or not after_setup_ok:
        rec["wall_time_s"] = timer.s()
        C.write_json(out.with_suffix(".json"), rec)
        raise SystemExit("[7.1-gpu] the first batch could not be rebuilt and verified; no forward pass was run")
    batch, k = batches[0], formats[0]
    fmt = FORMATS[k]
    tok, model = qa.tokenizer, qa.model
    model.eval()
    rec.update({"batch_format": k, "labels": [fmt["label"], fmt["negative"]], "lists": {}})
    ok = True
    with torch.no_grad():
        for name in LISTS:
            prompts = [fmt["prompt"].format(fact=f) for f in batch[name]]
            labels, partners = [fmt["label"]] * len(prompts), [fmt["negative"]] * len(prompts)
            m = MR.mass_target_probs(model, tok, prompts, labels, 0)
            r = RD.renormalized_target_probs(model, tok, prompts, labels, 0)
            pl = F2.masked_target_probs(model, tok, prompts, labels, 0).double()
            pp = F2.masked_target_probs(model, tok, prompts, partners, 0).double()
            mass_direct = torch.log(pl + pp)
            lm = MR.log_mass(m).double()
            eq = {"p": bool(torch.equal(m, r)), "log_label": bool(torch.equal(RD.log_pair(m)[0], RD.log_pair(r)[0])),
                  "log_partner": bool(torch.equal(RD.log_pair(m)[1], RD.log_pair(r)[1]))}
            diff = float((lm - mass_direct).abs().max())
            masses = lm.exp()[:, 0].tolist()
            rec["lists"][name] = {"rows": len(prompts), "equal": eq, "max_abs_log_mass_minus_direct": diff,
                                  "median_pair_mass": statistics.median(masses), "mean_minus_log_mass": float(-lm.mean())}
            ok = ok and all(eq.values()) and diff < 1e-4
            print(f"[7.1-gpu] {name}: equal {eq}, |log m - direct| {diff:.3e}, median pair mass {statistics.median(masses):.6f}", flush=True)
    rec["all_ok"] = ok
    rec["wall_time_s"] = timer.s()
    rec["peak_mem_gb"] = C.peak_mem_gb()
    C.write_json(out.with_suffix(".json"), rec)
    lines = ["# 7.1-gpu: label-mass readout against the renormalized readout, first training batch", "",
             f"Generated by scripts/p7/gpu_check.py. Base model (fresh LoRA), eval mode, padding side {rec['padding_side']}. Epoch 0, batch 0, "
             f"format {k} (labels {rec['labels']}). torch.equal on p and the pair; log mass against log(P(label) + P(partner)) from F2's softmax. Numbers only.", "",
             "| list | rows | p equal | log label equal | log partner equal | max abs log-mass difference | median pair mass | mean -log m |",
             "|---|---|---|---|---|---|---|---|"]
    for name in LISTS:
        x = rec["lists"][name]
        e = x["equal"]
        lines.append(f"| {name} | {x['rows']} | {e['p']} | {e['log_label']} | {e['log_partner']} | {x['max_abs_log_mass_minus_direct']:.3e} | "
                     f"{x['median_pair_mass']:.6f} | {x['mean_minus_log_mass']:.4f} |")
    lines += ["", f"All checks: {ok}"]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"[7.1-gpu] all ok {ok}; wall {rec['wall_time_s']} s")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
