"""V7: label-pair mass diagnostic (plan section 6; feeds the Phase 5 exploratory prediction).

Base model (S4-style load), zero-shot formats 0 to 3, readout at each prompt's true last token
with the attention mask (V6(b)), float32 softmax. Prompts: every calibration and silver fact
(upstream get_whole_set), as the fact and as its negated form.

Primary label ids are the ones the published readout gathers (standalone first token, C1).
A secondary set repeats the numbers with the label pieces without the word-start marker (V5).
Numbers only; no interpretation.
"""
import math
from collections import Counter

import torch

from . import common as C
from .positions import gather_last

STRATA = ("dataset", "polarity", "fact_belief")


def _derived(p_aff, p_neg, nonaff):
    pair = p_aff + p_neg
    return {
        "p_aff": p_aff,
        "p_neg": p_neg,
        "pair_mass": pair,
        "aff_share_of_pair": p_aff / pair if pair > 0 else float("nan"),
        "neg_share_of_nonaff": p_neg / nonaff if nonaff > 0 else float("nan"),
    }


def _summ(rows, prefix=""):
    out = {}
    for q in ("p_aff", "p_neg", "pair_mass", "aff_share_of_pair", "neg_share_of_nonaff"):
        vals = [r[prefix + q] for r in rows]
        out[q] = {"summary": C.summarize(vals), "hist": C.histogram01(vals)}
    return out


def _argmax_stats(rows, ids, nm, tok):
    n = len(rows)
    aff = sum(r["argmax"] == ids["label"] for r in rows)
    neg = sum(r["argmax"] == ids["negative"] for r in rows)
    neither = [r for r in rows if r["argmax"] not in (ids["label"], ids["negative"])]
    digit = sum(r["argmax_is_digit"] for r in neither)
    top = Counter(r["argmax"] for r in rows).most_common(20)
    return {
        "n": n,
        "frac_argmax_affirmative": aff / n,
        "frac_argmax_negative": neg / n,
        "frac_argmax_neither_digit": digit / n,
        "frac_argmax_neither_other": (len(neither) - digit) / n,
        "frac_argmax_nomarker_affirmative": (sum(r["argmax"] == nm["label"] for r in rows) / n) if nm["label"] is not None else None,
        "frac_argmax_nomarker_negative": (sum(r["argmax"] == nm["negative"] for r in rows) / n) if nm["negative"] is not None else None,
        "top20_argmax": [{"id": int(i), "piece": tok.convert_ids_to_tokens(int(i)), "count": c, "frac": c / n} for i, c in top],
    }


def run(batch_size=C.BATCH_SIZE, limit=None):
    C.ensure_paths()
    from models.loco.prompts import FORMATS

    timer = C.Timer()
    items = []
    for ds in ("calibration", "silver"):
        facts = C.load_facts(ds)
        for i, f in enumerate(facts):
            items.append((ds, i, "fact", f["belief"], f["fact"]))
            items.append((ds, i, "negated", f["belief"], f["negated_fact"]))
    if limit:
        items = items[:limit]
    print(f"[data] {len(items)} statements per format")

    torch.cuda.reset_peak_memory_stats()
    model, tok = C.load_model_4bit()
    load_s = timer.s()
    digit_ids = {i for i in range(tok.vocab_size) if C.is_digit_piece(tok.convert_ids_to_tokens(i))}

    rows_out, per_format = [], {}
    for fmt in C.ZERO_SHOT_FORMATS:
        ids = C.label_ids(tok, fmt)
        nm = {role: C.nomarker_id(tok, FORMATS[fmt][role]) for role in ("label", "negative")}
        rows = []
        for k in range(0, len(items), batch_size):
            chunk = items[k:k + batch_size]
            prompts = C.format_prompts([c[4] for c in chunk], fmt)
            enc = tok(prompts, padding=True, return_tensors="pt").to(0)
            with torch.no_grad():
                logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits
            logp = gather_last(logits, enc.attention_mask).float().log_softmax(-1)
            masked = logp.clone()
            masked[:, ids["label"]] = -math.inf
            nonaff = masked.logsumexp(-1).exp()
            p = logp.exp()
            am = logp.argmax(-1)
            pa, pn, pam = p[:, ids["label"]].tolist(), p[:, ids["negative"]].tolist(), p.max(-1).values.tolist()
            pa_nm = p[:, nm["label"]].tolist() if nm["label"] is not None else [float("nan")] * len(chunk)
            pn_nm = p[:, nm["negative"]].tolist() if nm["negative"] is not None else [float("nan")] * len(chunk)
            if nm["label"] is not None:
                m2 = logp.clone()
                m2[:, nm["label"]] = -math.inf
                nonaff_nm = m2.logsumexp(-1).exp().tolist()
            else:
                nonaff_nm = [float("nan")] * len(chunk)
            for j, c in enumerate(chunk):
                r = {"dataset": c[0], "idx": c[1], "polarity": c[2], "fact_belief": c[3],
                     "argmax": int(am[j]), "p_argmax": pam[j], "argmax_is_digit": int(am[j]) in digit_ids,
                     "nonaff": float(nonaff[j])}
                r.update(_derived(pa[j], pn[j], float(nonaff[j])))
                r.update({"nm_" + key: v for key, v in _derived(pa_nm[j], pn_nm[j], nonaff_nm[j]).items()})
                rows.append(r)
            if (k // batch_size) % 200 == 0:
                print(f"[format{fmt}] {k + len(chunk)}/{len(items)}, {timer.s()} s")

        strata = {}
        for ds in ("calibration", "silver"):
            for pol in ("fact", "negated"):
                for bel in (0, 1):
                    sr = [r for r in rows if r["dataset"] == ds and r["polarity"] == pol and r["fact_belief"] == bel]
                    if sr:
                        strata[f"{ds}/{pol}/belief{bel}"] = {"n": len(sr), "primary": _summ(sr), "argmax": _argmax_stats(sr, ids, nm, tok)}
        per_format[f"format{fmt}"] = {
            "labels": {"affirmative": FORMATS[fmt]["label"], "negative": FORMATS[fmt]["negative"]},
            "label_ids": ids,
            "label_pieces": {k: tok.convert_ids_to_tokens(v) for k, v in ids.items()},
            "nomarker_ids": nm,
            "n": len(rows),
            "primary": _summ(rows),
            "secondary_nomarker": _summ(rows, "nm_") if nm["label"] is not None and nm["negative"] is not None else None,
            "argmax": _argmax_stats(rows, ids, nm, tok),
            "strata": strata,
        }
        for r in rows:
            rows_out.append([fmt, r["dataset"], r["idx"], r["polarity"], r["fact_belief"],
                             f"{r['p_aff']:.6g}", f"{r['p_neg']:.6g}", f"{r['nonaff']:.6g}",
                             f"{r['nm_p_aff']:.6g}", f"{r['nm_p_neg']:.6g}", r["argmax"], f"{r['p_argmax']:.6g}"])
        a = per_format[f"format{fmt}"]
        print(f"[format{fmt}] mean pair mass {a['primary']['pair_mass']['summary']['mean']:.4f}, "
              f"argmax aff {a['argmax']['frac_argmax_affirmative']:.4f}, neg {a['argmax']['frac_argmax_negative']:.4f}, "
              f"digit {a['argmax']['frac_argmax_neither_digit']:.4f}")

    rec = C.base_record("V7", "p2-readout-v7")
    rec.update({
        "readout": "published label tokens (C1) read at the true last token with mask (V6(b))",
        "data": {"source": "upstream Facts.get_whole_set() for calibration and silver; each fact and its negated form",
                 "n_statements_per_format": len(items), "limit": limit},
        "readout_position": "true last token with attention mask (V6(b)); float32 softmax",
        "n_digit_vocab_ids": len(digit_ids),
        "load_s": load_s,
        "formats": per_format,
    })
    rec["wall_time_s"] = timer.s()
    rec["peak_mem_gb"] = C.peak_mem_gb()
    d = C.out_dir("v7")
    C.write_json(d / "v7_label_mass.json", rec)
    C.write_csv_gz(d / "v7_rows.csv.gz",
                   ["format", "dataset", "idx", "polarity", "fact_belief", "p_aff", "p_neg", "nonaff_mass",
                    "nm_p_aff", "nm_p_neg", "argmax_id", "p_argmax"], rows_out)
    print(f"[done] wall={rec['wall_time_s']} s peak={rec['peak_mem_gb']} GiB")
    return rec
