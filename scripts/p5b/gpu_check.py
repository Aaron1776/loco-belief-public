"""5b.1-gpu (a few minutes): the P5b readings equal F2 and the renormalized readout bit for bit on the
first real training batch (D36 c).

Setup as scripts/p5/readout_sanity.py (5.1-gpu): torch.manual_seed(1337), random.seed(1337), upstream
QA() (4-bit NF4, the LoRA wrapper with a fresh adapter whose B matrices are zero, so the outputs are
the base model's), AdamW, Trainer, prepare_data(); the first batch of epoch 0 and its drawn format
rebuilt with the verified procedure of scripts/p4/forward_readout_probe.py (the random streams
advanced to the states Phase 4 run 2 recorded at the epoch start; nothing is run if they are not
reached). On that batch, in eval mode without gradients, for each of the four prompt lists with the
drawn format's label (as the training loss reads them) and the tokenizer's padding side (right):
  src/p5b/prob_readout.readings(...)                 one forward
  src/fixes/f2_masked_readout.masked_target_probs    one forward (published, as in training)
  src/p5/readout.renormalized_target_probs           one forward (renormalized, as in training)
and torch.equal on the published P(label), the renormalized P(label) and both log-probabilities of
the pair. Numbers only. Run through scripts/upstream_env.sh (D12) in `loco`:
  scripts/upstream_env.sh python /workspace/scripts/p5b/gpu_check.py --out results/p5b/checks/gpu_check
"""
import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.diagnostics.released_eval import apply_gen_pad, check_split, import_upstream_run  # noqa: E402
from src.fixes import f2_masked_readout as F2  # noqa: E402
from src.p5 import readout as RD  # noqa: E402
from src.p5b import prob_readout as PR  # noqa: E402

REF = "results/p4/4_implication_published_f01_1337_F123467_r2/results.json"
LISTS = ("antecedent", "consequent", "neg_antecedent", "neg_consequent")


def _probe():
    spec = importlib.util.spec_from_file_location("p4_probe", REPO / "scripts/p4/forward_readout_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output path without extension, repo-relative")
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
                      checkpoints_path=str(REPO / "results/p5b/checks/unused_checkpoints"), optimizer=optimizer, gpu_id=0,
                      config=config, run_parallel=False, val_interval=config["val_interval"])
    after_setup_ok = P.py_sha() == ref["runtime"]["py_random_state_sha256_after_setup"]
    data = trainer.prepare_data()
    split = check_split(data)
    rec = C.base_record("5b.1-gpu", "5b.1_gpu_check")
    rec.update({"phase": "5b", "mode": "eval, torch.no_grad", "config_path": args.config, "reference_run": REF,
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
        raise SystemExit("[5b.1-gpu] the first batch could not be rebuilt and verified; no forward pass was run")
    batch, k = batches[0], formats[0]
    fmt = FORMATS[k]
    tok, model = qa.tokenizer, qa.model
    model.eval()
    rec.update({"batch_format": k, "labels": [fmt["label"], fmt["negative"]], "lists": {}})
    all_equal = True
    with torch.no_grad():
        for name in LISTS:
            prompts = [fmt["prompt"].format(fact=f) for f in batch[name]]
            labels = [fmt["label"]] * len(prompts)
            r = PR.readings(model, tok, prompts, fmt["label"], fmt["negative"], 0)
            pub = F2.masked_target_probs(model, tok, prompts, labels, 0).cpu()
            ren = RD.renormalized_target_probs(model, tok, prompts, labels, 0)
            lp_l, lp_o = RD.log_pair(ren)
            eq = {"published": bool(torch.equal(r["pub_aff"], pub)), "renormalized": bool(torch.equal(r["ren_aff"], ren.cpu())),
                  "log_label": bool(torch.equal(r["lp_pair"][0], lp_l.cpu())), "log_partner": bool(torch.equal(r["lp_pair"][1], lp_o.cpu()))}
            rec["lists"][name] = {"rows": len(prompts), "equal": eq, "finite": r["finite"], "gathered_ids": list(r["ids"]),
                                  "max_abs_diff_published": float((r["pub_aff"] - pub).abs().max()),
                                  "max_abs_diff_renormalized": float((r["ren_aff"] - ren.cpu()).abs().max())}
            all_equal = all_equal and all(eq.values()) and r["finite"]
            print(f"[5b.1-gpu] {name}: {len(prompts)} rows, equal {eq}", flush=True)
    rec["all_equal"] = all_equal
    rec["wall_time_s"] = timer.s()
    rec["peak_mem_gb"] = C.peak_mem_gb()
    C.write_json(out.with_suffix(".json"), rec)
    lines = ["# 5b.1-gpu: P5b readings against F2 and the renormalized readout, first training batch", "",
             f"Generated by scripts/p5b/gpu_check.py. Base model (fresh LoRA), eval mode, no gradients, padding side "
             f"{rec['padding_side']}. Epoch 0, batch 0, format {k} (labels {rec['labels']}). torch.equal per tensor. Numbers only.", "",
             "| list | rows | published equal | renormalized equal | log label equal | log partner equal | finite |", "|---|---|---|---|---|---|---|"]
    for name in LISTS:
        x = rec["lists"][name]
        e = x["equal"]
        lines.append(f"| {name} | {x['rows']} | {e['published']} | {e['renormalized']} | {e['log_label']} | {e['log_partner']} | {x['finite']} |")
    lines += ["", f"All equal: {all_equal}"]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"[5b.1-gpu] all equal {all_equal}; wrote {out}.json and .md; wall {rec['wall_time_s']} s")
    if not all_equal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
