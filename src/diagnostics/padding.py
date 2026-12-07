"""V6: padding and readout position (plan section 6, U4).

Readout (a), as released: upstream gpt_get_target_probs itself (right padding, position -1,
no attention mask, softmax in the logits dtype). Also replicated here to get the argmax token,
with the replication error recorded.
Readout (b): same input_ids with the attention mask, read at each row's true last token.
Both gather the affirmative label's standalone first token (C1, C2). (b) is reported with the
softmax in the logits dtype (comparable with (a)) and in float32.

Generation: right-padded (as released, upstream passes the mask through **in_prompts) versus
left-padded generate, greedy, max_new_tokens 4 (C10 uses sampling; greedy isolates padding).
Numbers only; no interpretation.
"""
import csv
import math
from collections import Counter

import torch

from . import common as C
from .positions import gather_last, n_pad

GEN_LISTS = ("antecedent", "consequent")


def _fwd(model, enc, use_mask):
    with torch.no_grad():
        return model(input_ids=enc.input_ids, attention_mask=enc.attention_mask if use_mask else None).logits


def _log(p):
    return math.log(max(p, 1e-45))


def readout_rows(model, tok, prompts, aff_id, upstream_fn=None, label_word=None):
    """Per-row readouts (a) and (b) for one batch of prompts."""
    enc = tok(prompts, padding=True, return_tensors="pt").to(0)
    pads = n_pad(enc.attention_mask).tolist()
    la = _fwd(model, enc, use_mask=False)[:, -1]
    pa = la.softmax(-1)
    lb = gather_last(_fwd(model, enc, use_mask=True), enc.attention_mask)
    pb = lb.softmax(-1)
    pb32 = lb.float().softmax(-1)
    up = None
    if upstream_fn is not None:
        with torch.no_grad():
            up = upstream_fn(model=model, tokenizer=tok, inputs=prompts, targets=[label_word] * len(prompts), gpu_id=0)[:, 0].float().tolist()
    out = []
    for i in range(len(prompts)):
        out.append({
            "n_pad": int(pads[i]),
            "p_a_upstream": up[i] if up is not None else None,
            "p_a": float(pa[i, aff_id]),
            "p_b": float(pb[i, aff_id]),
            "p_b_fp32": float(pb32[i, aff_id]),
            "argmax_a": int(pa[i].argmax()),
            "argmax_b": int(pb[i].argmax()),
        })
    return out


def single_rows(model, tok, prompts, aff_id):
    """Each prompt alone (no padding): the batching noise floor for readout (b)."""
    out = []
    for p in prompts:
        enc = tok([p], return_tensors="pt").to(0)
        last = _fwd(model, enc, use_mask=True)[0, -1]
        out.append({"p_single": float(last.softmax(-1)[aff_id]), "p_single_fp32": float(last.float().softmax(-1)[aff_id])})
    return out


def _abs_stats(xs):
    xs = [abs(x) for x in xs]
    return {"n": len(xs), "max_abs": max(xs) if xs else None, "mean_abs": sum(xs) / len(xs) if xs else None}


def _diff_summary(rows):
    return {
        "n": len(rows),
        "p_a_minus_p_b": C.summarize([r["p_a"] - r["p_b"] for r in rows]),
        "abs_p_a_minus_p_b": C.summarize([abs(r["p_a"] - r["p_b"]) for r in rows]),
        "log_p_a_minus_log_p_b": C.summarize([_log(r["p_a"]) - _log(r["p_b"]) for r in rows]),
        "argmax_agreement": (sum(r["argmax_a"] == r["argmax_b"] for r in rows) / len(rows)) if rows else None,
        "p_a": C.summarize([r["p_a"] for r in rows]),
        "p_b": C.summarize([r["p_b"] for r in rows]),
    }


def _gen(model, tok, prompts, side):
    tok.padding_side = side
    try:
        enc = tok(prompts, padding=True, return_tensors="pt").to(0)
    finally:
        tok.padding_side = "right"
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=4, pad_token_id=tok.pad_token_id)
    full = tok.batch_decode(out, skip_special_tokens=True)
    cont = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return enc, full, cont


def _wrapper_comparison(rows0, prompts0):
    path = C.RESULTS_DIR / "v11_probe" / "wrapper_batch.csv"
    if not path.exists():
        return {"available": False, "path": str(path.relative_to(C.REPO_ROOT))}
    with open(path) as f:
        wr = list(csv.DictReader(f))
    same_prompts = [w["prompt"] for w in wr] == prompts0
    out = {"available": True, "path": str(path.relative_to(C.REPO_ROOT)), "same_prompts": same_prompts, "n": len(wr)}
    if same_prompts:
        out["p_b_fp32_plain_minus_wrapper"] = _abs_stats([r["p_b_fp32"] - float(w["p_b_fp32"]) for r, w in zip(rows0, wr)])
        out["p_b_plain_minus_wrapper"] = _abs_stats([r["p_b"] - float(w["p_b"]) for r, w in zip(rows0, wr)])
    return out


def run(n_batches=50, n_gen_batches=10):
    C.ensure_paths()
    import torch as th
    from models.loco.model import gpt_get_target_probs
    from models.loco.prompts import FORMATS, postprocess_answers

    timer = C.Timer()
    n_constraints, batches = C.constraint_batches()
    print(f"[data] {n_constraints} calibration train constraints, {len(batches)} batches of {C.BATCH_SIZE}")
    th.cuda.reset_peak_memory_stats()
    model, tok = C.load_model_4bit()
    load_s = timer.s()
    ids = {f: C.label_ids(tok, f) for f in C.TRAIN_FORMATS}

    # ---- readout (a) vs (b)
    rows = []
    for b in range(min(n_batches, len(batches))):
        for fmt in C.TRAIN_FORMATS:
            for lst in C.PROMPT_LISTS:
                facts = batches[b][lst]
                prompts = C.format_prompts(facts, fmt)
                rr = readout_rows(model, tok, prompts, ids[fmt]["label"], gpt_get_target_probs, FORMATS[fmt]["label"])
                for i, r in enumerate(rr):
                    r.update({"batch": b, "format": fmt, "list": lst, "row": i, "prompt": prompts[i]})
                rows.extend(rr)
        if b % 10 == 0:
            print(f"[readout] batch {b} done, {timer.s()} s")
    read_s = timer.s()

    padded = [r for r in rows if r["n_pad"] > 0]
    unpadded = [r for r in rows if r["n_pad"] == 0]
    by_format = {}
    for fmt in C.TRAIN_FORMATS:
        fr = [r for r in rows if r["format"] == fmt]
        fp = [r for r in fr if r["n_pad"] > 0]
        by_format[f"format{fmt}"] = {
            "n": len(fr), "padded_fraction": len(fp) / len(fr),
            "padded": _diff_summary(fp), "unpadded": _diff_summary([r for r in fr if r["n_pad"] == 0]),
        }
    by_list = {lst: {"padded_fraction": sum(r["n_pad"] > 0 for r in rows if r["list"] == lst) / max(1, sum(r["list"] == lst for r in rows))}
               for lst in C.PROMPT_LISTS}

    # ---- noise floor and wrapper comparison on batch 0, format 0, antecedent
    rows0 = [r for r in rows if r["batch"] == 0 and r["format"] == 0 and r["list"] == "antecedent"]
    prompts0 = [r["prompt"] for r in rows0]
    single = single_rows(model, tok, prompts0, ids[0]["label"])
    noise = {
        "batch": "batch 0, format 0, antecedent",
        "p_b_minus_single": _abs_stats([r["p_b"] - s["p_single"] for r, s in zip(rows0, single)]),
        "p_b_fp32_minus_single_fp32": _abs_stats([r["p_b_fp32"] - s["p_single_fp32"] for r, s in zip(rows0, single)]),
        "padded_rows_p_b_minus_single": _abs_stats([r["p_b"] - s["p_single"] for r, s in zip(rows0, single) if r["n_pad"] > 0]),
        "unpadded_rows_p_a_minus_single": _abs_stats([r["p_a"] - s["p_single"] for r, s in zip(rows0, single) if r["n_pad"] == 0]),
    }
    wrapper = _wrapper_comparison(rows0, prompts0)

    # ---- generation, right vs left padding
    gen_rows = []
    for b in range(min(n_gen_batches, len(batches))):
        for fmt in C.TRAIN_FORMATS:
            for lst in GEN_LISTS:
                prompts = C.format_prompts(batches[b][lst], fmt)
                enc_r, full_r, cont_r = _gen(model, tok, prompts, "right")
                _, full_l, cont_l = _gen(model, tok, prompts, "left")
                ans_r, lab_r = postprocess_answers(prompts, full_r, fmt)
                ans_l, lab_l = postprocess_answers(prompts, full_l, fmt)
                pads = n_pad(enc_r.attention_mask).tolist()
                for i in range(len(prompts)):
                    gen_rows.append({
                        "batch": b, "format": fmt, "list": lst, "row": i, "n_pad_right": int(pads[i]),
                        "cont_right": cont_r[i], "cont_left": cont_l[i],
                        "upstream_answer_right": ans_r[i], "upstream_answer_left": ans_l[i],
                        "upstream_label_right": lab_r[i], "upstream_label_left": lab_l[i],
                    })
        print(f"[generate] batch {b} done, {timer.s()} s")

    def gen_summary(gr):
        if not gr:
            return {"n": 0}
        return {
            "n": len(gr),
            "identical_continuation": sum(g["cont_right"] == g["cont_left"] for g in gr) / len(gr),
            "identical_upstream_answer": sum(g["upstream_answer_right"] == g["upstream_answer_left"] for g in gr) / len(gr),
            "upstream_label_agreement": sum(g["upstream_label_right"] == g["upstream_label_left"] for g in gr) / len(gr),
            "upstream_label1_right": sum(g["upstream_label_right"] for g in gr),
            "upstream_label1_left": sum(g["upstream_label_left"] for g in gr),
            # upstream strips the prompt with str.replace on the decoded text; count rows where that failed
            "upstream_prompt_not_removed_right": sum("Answer:" in g["upstream_answer_right"] for g in gr),
            "upstream_prompt_not_removed_left": sum("Answer:" in g["upstream_answer_left"] for g in gr),
            "top_continuations_right": Counter(g["cont_right"] for g in gr).most_common(10),
            "top_continuations_left": Counter(g["cont_left"] for g in gr).most_common(10),
        }

    gen = {
        "decoding": "greedy (do_sample=False), max_new_tokens 4; upstream evaluation samples (C10)",
        "n_batches": min(n_gen_batches, len(batches)), "lists": list(GEN_LISTS), "formats": list(C.TRAIN_FORMATS),
        "all": gen_summary(gen_rows),
        "padded_right": gen_summary([g for g in gen_rows if g["n_pad_right"] > 0]),
        "unpadded_right": gen_summary([g for g in gen_rows if g["n_pad_right"] == 0]),
        "by_format": {f"format{f}": gen_summary([g for g in gen_rows if g["format"] == f]) for f in C.TRAIN_FORMATS},
    }

    rec = C.base_record("V6", "p2-readout-v6")
    rec.update({
        "readout": "(a) published: position -1, no mask; (b) true last token with mask; both gather the published label token",
        "data": {
            "source": "upstream get_dataset('decoder')['constraints']['train'] (calibration), random.seed and torch.manual_seed 1337, "
                      "torch.randperm with a Generator seeded 1337, batches of 64",
            "split_note": "not guaranteed equal to the frozen V11 split",
            "n_train_constraints": n_constraints, "n_batches_used": min(n_batches, len(batches)),
            "formats": list(C.TRAIN_FORMATS), "lists": list(C.PROMPT_LISTS),
        },
        "label_ids": {f"format{f}": ids[f] for f in C.TRAIN_FORMATS},
        "load_s": load_s, "readout_s": round(read_s - load_s, 1),
        "readout": {
            "n_prompts": len(rows),
            "padded_fraction": len(padded) / len(rows),
            "n_pad": C.summarize([r["n_pad"] for r in rows]),
            "n_pad_counts": dict(sorted(Counter(r["n_pad"] for r in rows).items())),
            "padded": _diff_summary(padded),
            "unpadded": _diff_summary(unpadded),
            "by_format": by_format,
            "padded_fraction_by_list": by_list,
            "upstream_replication_abs_error": _abs_stats([r["p_a_upstream"] - r["p_a"] for r in rows]),
            "noise_floor": noise,
            "wrapper_vs_plain_load": wrapper,
        },
        "generation": gen,
    })
    rec["wall_time_s"] = timer.s()
    rec["peak_mem_gb"] = C.peak_mem_gb()
    d = C.out_dir("v6")
    C.write_json(d / "v6_padding.json", rec)
    keys = ["batch", "format", "list", "row", "n_pad", "p_a_upstream", "p_a", "p_b", "p_b_fp32", "argmax_a", "argmax_b", "prompt"]
    C.write_csv_gz(d / "v6_rows.csv.gz", keys, [[r[k] for k in keys] for r in rows])
    gkeys = list(gen_rows[0].keys()) if gen_rows else []
    C.write_csv_gz(d / "v6_generation.csv.gz", gkeys, [[g[k] for k in gkeys] for g in gen_rows])
    print(f"[done] padded_fraction={rec['readout']['padded_fraction']:.4f} wall={rec['wall_time_s']} s peak={rec['peak_mem_gb']} GiB")
    return rec
