"""Forward-only readout probe on the Phase 3 checkpoints (owner-approved addition, 2026-11-05).

Measures, without gradients and with the model in eval mode, what the published readout sees on
real training batches for five states of the same 4-bit LoRA wrapper (Path B, as in training):
the base model (the wrapper's fresh LoRA, whose B matrices are zero) and the Phase 3 adapters
F-IMP epoch 3 and 4 and SUPER epoch 3 and 4. Training ran in train mode with LoRA dropout 0.05, so
these are not the training-time values.

Inputs, the same for every adapter: the first 8 batches of epoch 4 of the Phase 3 runs with the
format drawn for each. They are rebuilt, not assumed: the process is set up exactly as the training
driver sets it up (torch.manual_seed(1337), random.seed(1337), upstream QA(), AdamW, Trainer,
prepare_data()), and then the random streams are advanced epoch by epoch until they reach the
states the Phase 3 run recorded at the start of each epoch (sha256 of the Python random state and
of the torch CPU generator state, results.json "epochs"). The torch generator is advanced one
draw at a time with the call the DataLoader uses for its seeds (torch.empty((), int64).random_());
between two epoch starts the script iterates the real training loader once. If a recorded state is
not reached within the search bound, the script stops before any forward pass.
The loader is iterated the way the trainer iterates it, through the tqdm class the upstream trainer
imports (tqdm.auto, which is tqdm_asyncio): its constructor calls iter() on the loader once and
the loop calls it again, so an epoch's permutation seed is the third draw after the epoch start,
not the second. The first version of this script iterated the bare loader and therefore measured
8 real training batches that were not the first 8 of the epoch (verification 4.1-probe). The three Phase 3
runs recorded identical states, so F-IMP's record is used.

Per row (one prompt), at two positions, the probability under the full-vocabulary softmax of four
ids for the row's format, plus the argmax id and its probability:
  released   index -1 of the right-padded batch, forward pass without attention mask (the released
             readout, model.py L478 to 491)
  true_last  the last non-padding token, forward pass with the attention mask (fix F2)
  ids        the ids the readout gathers for the affirmative and the negative label (first token
             after BOS of the label alone: 1565, 2089 for format 0; 4874, 694 for format 1) and the
             marker-less pieces of the same labels (3009, 4541; 3582, 1217)
Prompt lists: antecedent and consequent facts, and the negated statements of both (the `all`
constraint uses all four; `implication` the first two).

Released loss on the same batches, forward only: upstream gpt_get_target_probs (unmodified) for the
probabilities and upstream ConstraintManager.sl() (unmodified) per constraint, with the signs and
grounding the trainer passes; `implication` for the F-IMP adapters, `all` for the SUPER adapters,
both for the base model. Counted: constraints with loss at least 20 (the cap is -log(1e-10) =
23.03, utils/constraints.py L6), at most 0.1, and between.

Numbers only. Run through scripts/upstream_env.sh (D12) in `loco`:
  scripts/upstream_env.sh python /workspace/scripts/p4/forward_readout_probe.py --out-dir results/p4/checks/forward_probe
Writes <out-dir>/<adapter>.json.gz (per-row values), probe.json (record, input reconstruction,
checkpoint verification, aggregates) and probe.md (generated tables).
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.diagnostics.released_eval import apply_gen_pad, check_split, import_upstream_run, load_checkpoint  # noqa: E402
from src.fixes import f2_masked_readout as F2  # noqa: E402
from src.p4 import gen_tokens as GT  # noqa: E402

LISTS = ("antecedent", "consequent", "neg_antecedent", "neg_consequent")
GROUPS = {"antecedent": "facts", "consequent": "facts", "neg_antecedent": "negated", "neg_consequent": "negated"}
POSITIONS = ("released", "true_last")
ID_NAMES = ("aff_gathered", "neg_gathered", "aff_markerless", "neg_markerless")
ADAPTERS = [  # (name, variant, epoch, constraint types scored)
    ("base", None, None, ("implication", "all")),
    ("implication_ep3", "implication", 3, ("implication",)),
    ("implication_ep4", "implication", 4, ("implication",)),
    ("all_ep3", "all", 3, ("all",)),
    ("all_ep4", "all", 4, ("all",)),
]
SEARCH_BOUND = 400


def py_sha():
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()


def torch_sha(torch):
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


def advance_to(torch, target, bound=SEARCH_BOUND):
    """Advance the torch CPU generator by DataLoader seed draws until its state hashes to target.
    Returns the number of draws, or None if the bound is reached."""
    for k in range(bound + 1):
        if torch_sha(torch) == target:
            return k
        torch.empty((), dtype=torch.int64).random_()
    return None


def rebuild_batches(torch, data, ref, epoch, n_batches, progress):
    """The first n_batches of `epoch` of the Phase 3 run recorded in ref, with their formats.
    progress is the tqdm class the upstream trainer wraps its loaders in (trainer.py L3, L227)."""
    report = {"reference_run": ref["run_id"], "epoch": epoch, "epochs": {}, "verified": False,
              "loader_wrapped_in": f"{progress.__module__}.{progress.__name__}"}
    train = data["constraints"]["train"]
    for entry in ref["epochs"]:
        e = entry["epoch"]
        draws = advance_to(torch, entry["torch_cpu_rng_sha256_at_start"])
        py_ok = py_sha() == entry["py_random_state_sha256_at_start"]
        report["epochs"][str(e)] = {"torch_seed_draws_to_reach_recorded_state": draws, "python_state_equals_recorded": py_ok}
        if draws is None or not py_ok:
            return None, None, report
        if e == epoch:
            formats = [random.choice([0, 1]) for _ in range(n_batches)]  # trainer.py L230, one per batch
            batches = []
            for i, b in enumerate(progress(train, disable=True)):
                if i >= n_batches:
                    break
                batches.append(b)
            report["verified"] = True
            return batches, formats, report
        formats = [random.choice([0, 1]) for _ in range(entry["n_batches"])]
        counts = {"0": formats.count(0), "1": formats.count(1)}
        report["epochs"][str(e)]["draw_counts_equal_recorded"] = counts == entry["format_draws"]
        n = sum(1 for _ in progress(train, disable=True))  # one full pass, wrapped as the trainer wraps it
        report["epochs"][str(e)]["batches_iterated"] = n
        if counts != entry["format_draws"] or n != entry["n_batches"]:
            return None, None, report
    return None, None, report


def expected_adapter_sha(variant, epoch):
    rec = json.loads((REPO / f"results/p3/3_{variant}_published_f01_1337/results.json").read_text())
    leaf = f"epoch-{epoch}-{variant}_Llama-2-7b-hf"
    for c in rec["checkpoints"]:
        if c["path"].endswith(leaf):
            return c["files_sha256"]["adapter_model.safetensors"], f"checkpoints/3_{variant}_published_f01_1337/{leaf}"
    raise SystemExit(f"[probe] no checkpoint record for {variant} epoch {epoch}")


def measure_list(torch, model, tok, prompts, ids4):
    """Per-row probabilities of the four ids and the argmax at both positions."""
    enc = tok(prompts, padding=True, return_tensors="pt").to(0)
    n_pad = (enc.attention_mask.shape[1] - enc.attention_mask.sum(1)).tolist()
    rows = torch.arange(enc.input_ids.shape[0], device=enc.input_ids.device)
    out = {}
    released = model(input_ids=enc.input_ids).logits.softmax(-1)[:, -1]  # as upstream L488 to 490
    idx = F2.last_token_index(enc.attention_mask).to(enc.input_ids.device)
    true_last = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits.softmax(-1)[rows, idx]
    for name, sel in (("released", released), ("true_last", true_last)):
        top = sel.max(-1)
        out[name] = {"p": sel[:, ids4].float().cpu().tolist(), "argmax": top.indices.cpu().tolist(), "argmax_p": top.values.float().cpu().tolist()}
    return n_pad, out


def summarize(values):
    return {"n": len(values), "mean": (sum(values) / len(values)) if values else None, "median": statistics.median(values) if values else None}


def aggregate(rows, formats_ids):
    """adapter rows -> {format: {group: {position: {padded|unpadded: stats}}}}"""
    out = {}
    for fmt in sorted({r["format"] for r in rows}):
        ids4 = formats_ids[fmt]
        for group in ("facts", "negated"):
            for pos in POSITIONS:
                for pad_name, want in (("padded", True), ("unpadded", False)):
                    sel = [r for r in rows if r["format"] == fmt and GROUPS[r["list"]] == group and (r["n_pad"] > 0) == want]
                    stats = {"n": len(sel)}
                    for j, name in enumerate(ID_NAMES):
                        s = summarize([r[pos]["p"][j] for r in sel])
                        stats[name] = {"id": ids4[j], "mean": s["mean"], "median": s["median"]}
                    am = [r[pos]["argmax"] for r in sel]
                    stats["argmax_fraction"] = {name: (am.count(ids4[j]) / len(am) if am else None) for j, name in enumerate(ID_NAMES)}
                    stats["argmax_fraction"]["other"] = (sum(1 for a in am if a not in ids4) / len(am)) if am else None
                    stats["argmax_p_mean"] = summarize([r[pos]["argmax_p"] for r in sel])["mean"]
                    out.setdefault(str(fmt), {}).setdefault(group, {}).setdefault(pos, {})[pad_name] = stats
    return out


def loss_counts(losses):
    return {"n": len(losses), "sum": sum(losses), "mean": sum(losses) / len(losses) if losses else None,
            "max": max(losses) if losses else None,
            "at_least_20": sum(x >= 20 for x in losses), "at_least_23": sum(x >= 23 for x in losses),
            "at_most_0.1": sum(x <= 0.1 for x in losses), "between": sum(0.1 < x < 20 for x in losses)}


def case_of(signs, grounding):
    """Sign and grounding case of a constraint as verification V3 and V4 name it, for example s11-g1x."""
    return f"s{signs[0]}{signs[1]}-g" + "".join("x" if v == -1 else str(v) for v in grounding)


def cap_by_case(cases, losses):
    """{case: {n, at_least_23, at_most_0.1, between}} over the constraints, plus the same split by
    whether the antecedent is true in the knowledge base (g_antecedent == 1)."""
    out = {"by_case": {}, "antecedent_true": {"n": 0, "at_least_23": 0}, "antecedent_not_true": {"n": 0, "at_least_23": 0}}
    for case, x in zip(cases, losses):
        d = out["by_case"].setdefault(case, {"n": 0, "at_least_23": 0, "at_most_0.1": 0, "between": 0})
        d["n"] += 1
        d["at_least_23"] += int(x >= 23)
        d["at_most_0.1"] += int(x <= 0.1)
        d["between"] += int(0.1 < x < 23)
        key = "antecedent_true" if case.split("-g")[1][0] == "1" else "antecedent_not_true"
        out[key]["n"] += 1
        out[key]["at_least_23"] += int(x >= 23)
    out["by_case"] = dict(sorted(out["by_case"].items()))
    return out


def fmt_num(x):
    if x is None:
        return ""
    return f"{x:.3e}" if abs(x) < 1e-3 and x != 0 else f"{x:.4f}"


def markdown(rec):
    lines = ["# Forward-only readout probe, Phase 3 checkpoints", "",
             "Generated by scripts/p4/forward_readout_probe.py. Eval mode, no gradient (training ran in train mode with LoRA dropout 0.05).",
             f"Inputs: the first {rec['n_batches']} batches of epoch {rec['epoch']} of the Phase 3 runs, formats {rec['batch_formats']}; "
             f"reconstruction verified: {rec['input_reconstruction']['verified']}. Numbers only.", "",
             "## Probabilities of the four label ids and the argmax", "",
             "released: index -1 of the right-padded batch, no attention mask. true_last: last non-padding token, with the mask.",
             "Columns: mean / median probability of the id over the rows; argmax fractions over the same rows.", "",
             "| adapter | format | prompts | position | rows | n | aff gathered | neg gathered | aff marker-less | neg marker-less | argmax: aff g / neg g / aff m / neg m / other | mean argmax p |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in rec["adapters"].items():
        for fmt, groups in a["aggregate"].items():
            for group, positions in groups.items():
                for pos, pads in positions.items():
                    for pad_name, s in pads.items():
                        if not s["n"]:
                            continue
                        cells = " | ".join(f"{fmt_num(s[k]['mean'])} / {fmt_num(s[k]['median'])}" for k in ID_NAMES)
                        af = s["argmax_fraction"]
                        frac = " / ".join(f"{af[k]:.3f}" for k in ID_NAMES + ("other",))
                        lines.append(f"| {name} | {fmt} | {group} | {pos} | {pad_name} | {s['n']} | {cells} | {frac} | {fmt_num(s['argmax_p_mean'])} |")
    ids = rec["format_ids"]
    lines += ["", "Ids per format (aff gathered, neg gathered, aff marker-less, neg marker-less): " +
              "; ".join(f"format {k}: {v}" for k, v in ids.items()), "",
              "## Released loss, forward only (upstream gpt_get_target_probs and sl(), per constraint)", "",
              "| adapter | constraint | format | constraints | batch-sum total | mean | max | loss >= 20 | loss >= 23 | loss <= 0.1 | between |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in rec["adapters"].items():
        for ctype, per in a["loss"].items():
            for fmt, c in per["by_format"].items():
                lines.append(f"| {name} | {ctype} | {fmt} | {c['n']} | {c['sum']:.4f} | {c['mean']:.4f} | {c['max']:.4f} | {c['at_least_20']} | {c['at_least_23']} | {c['at_most_0.1']} | {c['between']} |")
    lines += ["", "Constraints at the cap (loss at least 23) by sign and grounding case (s<antecedent sign><consequent sign>-g<antecedent ground label><consequent ground label>, x = ungrounded):", "",
              "| adapter | constraint | case | constraints | loss >= 23 | loss <= 0.1 | between |", "|---|---|---|---|---|---|---|"]
    for name, a in rec["adapters"].items():
        for ctype, per in a["loss"].items():
            for case, c in per["cap_by_case"]["by_case"].items():
                lines.append(f"| {name} | {ctype} | {case} | {c['n']} | {c['at_least_23']} | {c['at_most_0.1']} | {c['between']} |")
            t, f = per["cap_by_case"]["antecedent_true"], per["cap_by_case"]["antecedent_not_true"]
            lines.append(f"| {name} | {ctype} | antecedent true in the knowledge base | {t['n']} | {t['at_least_23']} | | |")
            lines.append(f"| {name} | {ctype} | antecedent not true or ungrounded | {f['n']} | {f['at_least_23']} | | |")
    lines += ["", "Per batch (released loss, batch sum as the trainer computes it):", "",
              "| adapter | constraint | " + " | ".join(f"batch {i} (f{f})" for i, f in enumerate(rec["batch_formats"])) + " |",
              "|---|---|" + "---|" * rec["n_batches"]]
    for name, a in rec["adapters"].items():
        for ctype, per in a["loss"].items():
            lines.append(f"| {name} | {ctype} | " + " | ".join(f"{x:.4f}" for x in per["batch_sums"]) + " |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="output directory, repo-relative")
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--epoch", type=int, default=4)
    ap.add_argument("--config", default="configs/repro/train_llama2_7b_implication.json", help="training config the setup replays")
    ap.add_argument("--adapters", nargs="+", default=[a[0] for a in ADAPTERS], choices=[a[0] for a in ADAPTERS],
                    help="states to measure (default all five); `base` alone with --epoch 0 checks the rebuilt batches against the "
                         "logged first-batch loss of the Phase 3 run, which is exact at batch 0 because the fresh LoRA's B is zero")
    args = ap.parse_args(argv)

    timer = C.Timer()
    C.ensure_paths()
    out = REPO / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((REPO / args.config).read_text())
    config["lr_scheduler"] = False
    ref = json.loads((REPO / "results/p3/3_implication_published_f01_1337/results.json").read_text())
    ref_all = json.loads((REPO / "results/p3/3_all_published_f01_1337/results.json").read_text())
    same_states = all(a["py_random_state_sha256_at_start"] == b["py_random_state_sha256_at_start"] and
                      a["torch_cpu_rng_sha256_at_start"] == b["torch_cpu_rng_sha256_at_start"]
                      for a, b in zip(ref["epochs"], ref_all["epochs"]))

    # the training driver's setup (src/p3/train_released.run, run.py L27 to 65), no fix installed
    _, stub = import_upstream_run()
    import torch
    from torch.optim import AdamW
    from utils.constraints import ConstraintManager
    from models.loco.model import QA, gpt_get_target_probs
    from models.loco.prompts import FORMATS
    from models.loco.trainer import Trainer, DEFAULT_CONFIG
    from models.loco.trainer import tqdm as trainer_tqdm

    torch.manual_seed(C.SEED)
    random.seed(C.SEED)
    qa = QA(quantization=config["quantization"], model_hf_name=config["model"],
            factuality=DEFAULT_CONFIG["factuality"], use_table_truth=DEFAULT_CONFIG["use_table_truth"], gpu_id=0)
    gen_pad = apply_gen_pad(qa)
    cm = ConstraintManager()
    optimizer = AdamW(qa.parameters(), lr=config["lr"])
    qa.to(0)
    trainer = Trainer(model=qa, lr=config["lr"], constraint_mg=cm, wandb=None, checkpoints_path=str(out / "unused_checkpoints"),
                      optimizer=optimizer, gpu_id=0, config=config, run_parallel=False, val_interval=config["val_interval"])
    after_setup_ok = py_sha() == ref["runtime"]["py_random_state_sha256_after_setup"]
    data = trainer.prepare_data()
    split = check_split(data)

    rec = C.base_record("4.1-probe", "4.1_forward_probe")
    rec.update({"phase": "4", "fixes": [], "readout": "published (released position) and the F2 position, forward only",
                "mode": "eval, torch.no_grad", "config_path": args.config, "n_batches": args.n_batches, "epoch": args.epoch,
                "shims": {"S-wandb": stub, "S-gen-pad": {"applied": True, "pad_token_id_old_new": gen_pad}},
                "padding_side": qa.tokenizer.padding_side, "pad_token_id": qa.tokenizer.pad_token_id,
                "split_check": split, "python_state_after_setup_equals_recorded": after_setup_ok,
                "phase3_runs_recorded_identical_states": same_states, "adapters": {}})
    batches, formats, report = rebuild_batches(torch, data, ref, args.epoch, args.n_batches, trainer_tqdm)
    rec["input_reconstruction"] = report
    print(f"[probe] input reconstruction: {json.dumps(report)}", flush=True)
    if batches is None or not split["all_equal"] or not after_setup_ok or not same_states:
        rec["wall_time_s"] = timer.s()
        C.write_json(out / "probe.json", rec)
        raise SystemExit("[probe] the epoch's batches could not be rebuilt and verified; no forward pass was run")
    rec["batch_formats"] = formats
    rec["batch_sizes"] = [len(b["antecedent"]) for b in batches]

    tok, model = qa.tokenizer, qa.model
    model.eval()
    formats_ids = {}
    for k in sorted(set(formats)):
        aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
        ga, sa = GT.label_ids(tok, aff)
        gn, sn = GT.label_ids(tok, neg)
        formats_ids[k] = [ga, gn, sorted(sa - {ga})[0], sorted(sn - {gn})[0]]
    rec["format_ids"] = {str(k): v for k, v in formats_ids.items()}
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    rec["base_reference"] = {"note": "the wrapper's fresh LoRA before any adapter is loaded", "n_lora_B_tensors": len(lora_b),
                             "max_abs_lora_B": max(float(p.detach().abs().max()) for p in lora_b)}

    for name, variant, epoch, ctypes in ADAPTERS:
        if name not in args.adapters:
            continue
        t0 = time.time()
        info = None
        if variant is not None:
            want, path = expected_adapter_sha(variant, epoch)
            info = load_checkpoint(qa, path, "peft-state-dict", True)
            info["expected_adapter_model_sha256"] = want
            info["sha256_equals_phase3_record"] = info["adapter_model_sha256"] == want
            info.pop("adapter_config", None)
            if not info["sha256_equals_phase3_record"]:
                rec["adapters"][name] = {"checkpoint": info}
                C.write_json(out / "probe.json", rec)
                raise SystemExit(f"[probe] {path}: adapter hash differs from the Phase 3 record")
            model.eval()
        rows, loss = [], {c: {"per_constraint": [], "batch_sums": [], "formats": [], "cases": []} for c in ctypes}
        max_readout_diff = 0.0
        with torch.no_grad():
            for bi, (batch, k) in enumerate(zip(batches, formats)):
                label = FORMATS[k]["label"]
                probs = {}
                for lst in LISTS:
                    prompts = [FORMATS[k]["prompt"].format(fact=p) for p in batch[lst]]  # trainer.py L233 to 236
                    n_pad, m = measure_list(torch, model, tok, prompts, formats_ids[k])
                    probs[lst] = gpt_get_target_probs(model=model, tokenizer=tok, inputs=prompts, targets=[label] * len(prompts), gpu_id=0)
                    ours = torch.tensor([p[0] for p in m["released"]["p"]])
                    max_readout_diff = max(max_readout_diff, float((probs[lst][:, 0].float().cpu() - ours).abs().max()))
                    for i in range(len(prompts)):
                        rows.append({"batch": bi, "row": i, "list": lst, "format": k, "n_pad": int(n_pad[i]),
                                     **{pos: {"p": m[pos]["p"][i], "argmax": m[pos]["argmax"][i], "argmax_p": m[pos]["argmax_p"][i]} for pos in POSITIONS}})
                symbols = torch.stack((batch["s_antecedent"], batch["s_consequent"]), dim=1)  # trainer.py L257
                facts = list(zip(batch["g_antecedent"].tolist(), batch["g_consequent"].tolist()))  # L256
                for ctype in ctypes:
                    neg = ctype == "all"
                    kw = dict(p1=probs["antecedent"], p2=probs["consequent"], p1_not=probs["neg_antecedent"] if neg else None,
                              p2_not=probs["neg_consequent"] if neg else None)
                    total = float(cm.sl(batch_symbols=symbols, batch_facts=facts, constraint=ctype, **kw))
                    per = []
                    for i in range(len(facts)):
                        one = {key: (None if v is None else v[i:i + 1]) for key, v in kw.items()}
                        per.append(float(cm.sl(batch_symbols=symbols[i:i + 1], batch_facts=[facts[i]], constraint=ctype, **one)))
                    loss[ctype]["per_constraint"].append(per)
                    loss[ctype]["batch_sums"].append(total)
                    loss[ctype]["formats"].append(k)
                    loss[ctype]["cases"].append([case_of((int(s[0]), int(s[1])), g) for s, g in zip(symbols.tolist(), facts)])
        entry = {"variant": variant, "epoch": epoch, "checkpoint": info, "n_rows": len(rows),
                 "max_abs_diff_upstream_readout_vs_ours_at_released_position": max_readout_diff,
                 "aggregate": aggregate(rows, formats_ids), "loss": {}, "seconds": round(time.time() - t0, 1)}
        for ctype, d in loss.items():
            flat = [x for per in d["per_constraint"] for x in per]
            by_format = {str(k): loss_counts([x for per, f in zip(d["per_constraint"], d["formats"]) if f == k for x in per])
                         for k in sorted(set(d["formats"]))}
            entry["loss"][ctype] = {"batch_sums": d["batch_sums"], "all": loss_counts(flat), "by_format": by_format,
                                    "cap_by_case": cap_by_case([c for cs in d["cases"] for c in cs], flat),
                                    "max_abs_diff_batch_sum_vs_sum_of_constraints": max(abs(t - sum(per)) for t, per in zip(d["batch_sums"], d["per_constraint"]))}
        rec["adapters"][name] = entry
        with gzip.open(out / f"{name}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"adapter": name, "rows": rows, "loss_per_constraint": {c: d["per_constraint"] for c, d in loss.items()},
                       "constraint_cases": {c: d["cases"] for c, d in loss.items()}}, f, separators=(",", ":"))
        print(f"[probe] {name}: {len(rows)} rows, {entry['seconds']} s; loss " +
              "; ".join(f"{c} >=20: {e['all']['at_least_20']} <=0.1: {e['all']['at_most_0.1']} of {e['all']['n']}" for c, e in entry["loss"].items()), flush=True)
        rec["wall_time_s"] = timer.s()
        rec["peak_mem_gb"] = C.peak_mem_gb()
        C.write_json(out / "probe.json", rec)
    (out / "probe.md").write_text("\n".join(markdown(rec)) + "\n")
    print("\n".join(markdown(rec)))
    assert math.isfinite(rec["wall_time_s"])


if __name__ == "__main__":
    main()
