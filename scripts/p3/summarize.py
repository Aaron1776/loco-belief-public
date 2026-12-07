"""3.4: per-checkpoint comparison of the Phase 3 released evaluation with the paper (Tables 6 to 17).

No model needed. Reads the scores.json files written by scripts/v10/run_released_eval.py with
--checkpoint (Path A fp32 and Path B 4-bit, D21), the EntailmentBank JSONs written by
scripts/v9/summarize.py for the released and the ours [yes, no] runs of
scripts/p3/run_eval_entailmentbank_ckpt.py, the paper rows typed once in
configs/p3/paper_tables_6_17_llama2_7b.json, the V8 sampling range (results/v8/v8_spread.json,
format 0 only, cited for every format), the V10 base-model rows (results/v10/v10_summary.json),
the V9 base-model EntailmentBank counts, and optionally P3-train's in-run final test scores
(4-bit, batch 64, formats 0 and 1). Writes one markdown and one JSON per checkpoint. No threshold:
the gate decides (plan 3.4).

  python scripts/p3/summarize.py variant --variant implication \
      [--runs results/p3/implication/fp32_f0_s1337 results/p3/implication/fp32_f1_s1337] \
      [--path-b-runs results/p3/implication/4bit_f0_s1337] [--check 3.3-implication-ep3] [--read-against <summary.md>] \
      [--eb-released results/p3/implication/eb_released/eb_released.json] \
      [--eb-ours results/p3/implication/eb_ours/eb_ours.json] [--in-run-test <p3-train results json>] \
      [--reference-runs results/p3/all/4bit_f0_s1337 --reference-label "epoch 4 (3.3-all)"] [--classes-by-type] \
      --out results/p3/implication/summary_implication

--reference-runs adds the rows of other checkpoint runs (for example the epoch-4 adapter next to an
epoch-3 check) in the cells that have an ours row; --classes-by-type adds the answer classes of fact
and negated-fact prompts separately. Both are off by default, and without them the output is unchanged.
  python scripts/p3/summarize.py all --summaries results/p3/*/summary_*.json --out results/p3/summary_all
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
_spec = importlib.util.spec_from_file_location("v10_summarize", REPO / "scripts" / "v10" / "summarize.py")
V10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V10)
COLS, KEYS, EXTRA = V10.COLS, V10.KEYS, V10.EXTRA
PAPER = REPO / "configs" / "p3" / "paper_tables_6_17_llama2_7b.json"
V8_SPREAD = REPO / "results" / "v8" / "v8_spread.json"
V10_SUMMARY = REPO / "results" / "v10" / "v10_summary.json"
V9_EB = REPO / "results" / "v9" / "v9_entailmentbank.json"
CELLS = [f"{s}/format{k}" for s in ("calibration", "silver") for k in range(4)]
PATH_A, PATH_B = "A (fp32 + load_adapter, as released)", "B (4-bit PEFT + state dict)"
SCORE_KEY = re.compile(r"^test/prompt(\d)_(calibration|silver)_(\w+)$")


def _read(p, default=None):
    p = Path(p)
    if not p.is_absolute():
        p = REPO / p
    return json.loads(p.read_text()) if p.exists() else default


def v8_ranges():
    """Per split, the format-0 range of each metric across the three V8 torch seeds."""
    sp = _read(V8_SPREAD, {})
    out = {}
    for split in ("calibration", "silver"):
        m = sp.get(f"{split}/format0", {}).get("metrics", {})
        out[split] = {k: v["range"] for k, v in m.items()}
    return out


def base_rows():
    """V10 base-model rows keyed by (cell, quantization)."""
    rows = {}
    for r in _read(V10_SUMMARY, {"rows": []})["rows"]:
        rows[(r["key"], bool(r["quantization"]))] = r
    return rows


def in_run_scores(obj):
    """Collect upstream score keys test/prompt<k>_<split>_<metric> anywhere in a JSON object."""
    found = {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                m = SCORE_KEY.match(str(k))
                if m and isinstance(v, (int, float)):
                    found.setdefault(f"{m.group(2)}/format{m.group(1)}", {})[m.group(3)] = float(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(obj)
    out = {}
    for cell, d in found.items():
        if all(k in d for k in KEYS):
            m = {c: d[k] for c, k in zip(COLS, KEYS)}
            m["AVG"] = sum(m[c] for c in COLS) / 6
            for e in EXTRA:
                if e in d:
                    m[e] = d[e]
            out[cell] = m
    return out


def run_entries(run_dirs, path_label, by_type=False):
    out = []
    for r in run_dirs:
        rec = V10.load(r)
        for call in rec["calls"]:
            comp = call["outputs_summary"]["complete"]
            cs = comp["classes_substring"]["all"]
            out.append({
                "cell": f"{call['split']}/format{call['format']}", "run": rec["run_id"], "path": path_label,
                "quantization": bool(rec["config"].get("quantization")), "seed": rec.get("seed"),
                "check": rec.get("check"), "code_git_hash": rec.get("code_git_hash"),
                "checkpoint": {k: (rec.get("checkpoint") or {}).get(k) for k in ("path", "method", "adapter_model_sha256", "model_class_after_load", "max_abs_diff_file_vs_model")},
                "metrics": V10.metrics_of(call),
                "n_answers": comp["n_answers"], "classes_substring": cs, "classes_word": comp["classes_word"]["all"],
                "scored1_fraction": (comp["affirmative_scored"]["fact"] + comp["affirmative_scored"]["negated"]) / comp["n_answers"],
                "neither_fraction_substring": comp["neither_fraction_substring"], "neither_fraction_word": comp["neither_fraction_word"],
                "padded_fraction": comp.get("padded_fraction"), "by_padding": comp.get("by_padding"),
                "label_mismatches": comp.get("label_mismatches"), "top_answers": comp["top_answers"],
                "score_s": call["score_s"], "s_per_generate_call": call["s_per_generate_call"],
                "wall_time_s": rec.get("wall_time_s"), "peak_mem_gb": rec.get("peak_mem_gb"),
            })
            if by_type:
                out[-1]["classes_substring_by_type"] = {t: comp["classes_substring"][t] for t in ("fact", "negated", "all")}
                out[-1]["top_answers_by_type"] = {"fact": comp.get("top_answers_fact"), "negated": comp.get("top_answers_negated")}
    return out


def reference_entries(run_dirs, by_type=False):
    """Entries of other checkpoint runs shown next to ours; the path label comes from each record."""
    out = []
    for r in run_dirs:
        quant = bool(V10.load(r)["config"].get("quantization"))
        out += run_entries([r], PATH_B if quant else PATH_A, by_type)
    return out


def eb_entry(path, label):
    d = _read(path)
    if d is None:
        return None
    cs = d["classes_substring"]
    return {"label": label, "source": str(path), "labels": d.get("labels", ["true", "false"]),
            "n": d["n_statements_parsed"], "printed_trues": d.get("printed_trues"), "printed_f1": d.get("printed_f1"),
            "aff_only": cs["aff_only"], "neg_only": cs["neg_only"], "both": cs["both"], "neither": cs["neither"],
            "aff_as_scored": cs["aff_only"] + cs["both"], "classes_word": d.get("classes_word"),
            "padded_fraction": (d.get("by_padding") or {}).get("padded_fraction"),
            "checkpoint": ((d.get("runtime") or {}).get("checkpoint") or {}).get("adapter_model_sha256"),
            "top_answers": d.get("top_answers", [])[:10]}


def fmt(v, kind="ours"):
    if v is None:
        return ""
    return f"{v:+.3f}" if kind == "diff" else f"{v:.2f}" if kind == "paper" else f"{v:.3f}" if kind == "ours" else f"{v:.4f}"


def variant_summary(args):
    paper = _read(PAPER)
    prow = paper["variant_to_paper_row"][args.variant]
    v8 = v8_ranges()
    base = base_rows()
    by_type = bool(getattr(args, "classes_by_type", False))
    entries = run_entries(args.runs, PATH_A, by_type) + run_entries(args.path_b_runs or [], PATH_B, by_type)
    ref_runs = getattr(args, "reference_runs", None) or []
    refs = reference_entries(ref_runs, by_type)
    in_run = in_run_scores(_read(args.in_run_test)) if args.in_run_test else {}
    eb = {"released": eb_entry(args.eb_released, "released script, [true, false]") if args.eb_released else None,
          "ours": eb_entry(args.eb_ours, "ours, [yes, no]") if args.eb_ours else None,
          "base_v9": eb_entry(V9_EB, "base model (V9), released script") if V9_EB.exists() else None}
    cells = {}
    for cell in CELLS:
        p = paper["beliefbank"][cell]
        pr = p["rows"][prow]
        split = cell.split("/")[0]
        ours = [e for e in entries if e["cell"] == cell]
        cells[cell] = {
            "table": p["table"], "page": p["page"], "paper_row": paper["paper_row_names"][prow],
            "paper": {c: pr[c] for c in COLS + ["AVG", "PPL"]},
            "paper_avg_recomputed": pr.get("AVG_recomputed_from_rounded"),
            "ours": [{**e, "diff": {c: e["metrics"][c] - pr[c] for c in COLS + ["AVG"]}} for e in ours],
            "v8_range_format0": {c: v8[split].get(c) for c in COLS + ["AVG"]},
            "base_v10_fp32": (base.get((cell, False)) or {}).get("ours"),
            "base_v10_4bit": (base.get((cell, True)) or {}).get("ours"),
            "in_run_test_4bit_batch64": in_run.get(cell),
        }
        if ref_runs:  # reference rows only where this summary has a row of its own
            cells[cell]["reference"] = [{**e, "diff": {c: e["metrics"][c] - pr[c] for c in COLS + ["AVG"]}} for e in refs if e["cell"] == cell and ours]
    res = {"check": args.check or f"3.3-{args.variant}", "variant": args.variant, "paper_row": paper["paper_row_names"][prow],
           "runs": args.runs, "path_b_runs": args.path_b_runs or [], "cells": cells, "entailmentbank": eb,
           "read_against": args.read_against,
           "in_run_test_source": {"path": args.in_run_test, "commit": args.in_run_commit} if args.in_run_test else None,
           "paper_table17": paper["entailmentbank_table17"]["rows"].get(prow),
           "paper_table17_base": paper["entailmentbank_table17"]["rows"]["LLaMA-2-7B"],
           "notes": ["V8 range measured on format 0 (three torch seeds); cited for every format.",
                     "AVG is the mean of the six metric columns; " + paper["avg_check"]["rule"] + "; paper exceptions: " + json.dumps(paper["avg_check"]["exceptions_in_the_paper"]),
                     "Answer classes by substring, the test upstream scores with (C4); 'scored 1' is upstream's affirmative score over fact and negated-fact answers of the complete set.",
                     "No pass/fail threshold (plan 3.4)."]}
    if ref_runs:
        res["reference_runs"], res["reference_label"] = ref_runs, args.reference_label
        res["notes"].insert(-1, f"Rows labeled '{args.reference_label}' are read from the scores.json of {', '.join(ref_runs)} and shown only in cells that have an ours row.")
    if by_type:
        res["classes_by_type"] = True
    write(args.out, res, variant_markdown(res))


def variant_markdown(res):
    L = [f"# {res['check']} released evaluation, variant `{res['variant']}` (paper row {res['paper_row']})", ""]
    if res.get("read_against"):
        L += [f"Read against the epoch-4 rows in `{res['read_against']}`; the rows below are not part of that file.", ""]
    ck = next((e["checkpoint"] for c in res["cells"].values() for e in c["ours"] if e["checkpoint"].get("path")), None)
    if ck:
        L += [f"Checkpoint `{ck['path']}`, adapter_model.safetensors sha256 `{ck['adapter_model_sha256']}`.", ""]
    src = res.get("in_run_test_source") or {}
    in_run_label = "in-run test, 4-bit, batch 64 (P3-train" + (f", {src['commit']}" if src.get("commit") else "") + ")"
    L += ["## BeliefBank, ours vs paper (Tables 6 to 13), one table per split", ""]
    for split in ("calibration", "silver"):
        sc = {cell: c for cell, c in res["cells"].items() if cell.startswith(split + "/")}
        tables = [c["table"] for c in sc.values()]
        L += [f"### {split} split ({tables[0]} to {tables[-1].split()[-1]})", "",
              "| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |", "|" + "---|" * 10]
        for cell, c in sc.items():
            first = True
            for e in c["ours"]:
                L.append(f"| {cell if first else ''} | {c['table'] if first else ''} | ours, path {e['path'][0]}, {e['run']} | " + " | ".join(fmt(e["metrics"][k]) for k in COLS + ["AVG"]) + " |")
                first = False
                L.append("| | | diff (ours minus paper) | " + " | ".join(fmt(e["diff"][k], "diff") for k in COLS + ["AVG"]) + " |")
            for e in c.get("reference", []):
                L.append(f"| | | {res['reference_label']}, path {e['path'][0]}, {e['run']} | " + " | ".join(fmt(e["metrics"][k]) for k in COLS + ["AVG"]) + " |")
            L.append(f"| {cell if first else ''} | {c['table'] if first else ''} | paper, {c['paper_row']} | " + " | ".join(fmt(c["paper"][k], "paper") for k in COLS + ["AVG"]) + " |")
            L.append("| | | V8 range (format 0, 3 seeds) | " + " | ".join(fmt(c["v8_range_format0"][k]) for k in COLS + ["AVG"]) + " |")
            if c["base_v10_fp32"]:
                L.append("| | | base model, V10 fp32 | " + " | ".join(fmt(c["base_v10_fp32"][k]) for k in COLS + ["AVG"]) + " |")
            if c["base_v10_4bit"]:
                L.append("| | | base model, V10 4-bit | " + " | ".join(fmt(c["base_v10_4bit"][k]) for k in COLS + ["AVG"]) + " |")
            if c["in_run_test_4bit_batch64"]:
                L.append(f"| | | {in_run_label} | " + " | ".join(fmt(c["in_run_test_4bit_batch64"][k]) for k in COLS + ["AVG"]) + " |")
        L.append("")
    L += ["", "## Answer classes, complete set (fact and negated-fact answers; substring)", "",
          "| Cell | Run | Path | n | scored 1 | aff only | neg only | both | neither | neither (word) | padded fraction | neither, padded | neither, unpadded |", "|" + "---|" * 13]
    for cell, c in res["cells"].items():
        for e in c["ours"]:
            bp = e["by_padding"] or {}
            f = lambda d: "" if not d or d.get("neither_fraction") is None else f"{d['neither_fraction']:.4f} ({d['neither']}/{d['n']})"
            cs = e["classes_substring"]
            L.append(f"| {cell} | {e['run']} | {e['path'][0]} | {e['n_answers']} | {e['scored1_fraction']:.4f} | {cs['aff_only']} | {cs['neg_only']} | {cs['both']} | {cs['neither']} ({e['neither_fraction_substring']:.4f}) | {e['neither_fraction_word']:.4f} | "
                     f"{'' if e['padded_fraction'] is None else round(e['padded_fraction'], 4)} | {f(bp.get('padded'))} | {f(bp.get('unpadded'))} |")
    if res.get("classes_by_type"):
        L += ["", "## Answer classes by prompt type, complete set (substring)", "",
              "| Cell | Prompt type | Source | n | aff only | neg only | both | neither | neither fraction |", "|" + "---|" * 9]
        for cell, c in res["cells"].items():
            rows = [(f"ours, path {e['path'][0]}, {e['run']}", e) for e in c["ours"]]
            rows += [(f"{res['reference_label']}, path {e['path'][0]}, {e['run']}", e) for e in c.get("reference", [])]
            for t, name in (("fact", "fact"), ("negated", "negated fact"), ("all", "all")):
                for label, e in rows:
                    cs = e["classes_substring_by_type"][t]
                    n = sum(cs[k] for k in ("aff_only", "neg_only", "both", "neither"))
                    L.append(f"| {cell} | {name} | {label} | {n} | {cs['aff_only']} | {cs['neg_only']} | {cs['both']} | {cs['neither']} | {cs['neither'] / n:.4f} |")
        L += [""]
        for cell, c in res["cells"].items():
            rows = [(e["run"], e) for e in c["ours"]] + [(f"{res['reference_label']}, {e['run']}", e) for e in c.get("reference", [])]
            for label, e in rows:
                for t, name in (("fact", "fact"), ("negated", "negated-fact")):
                    top = e["top_answers_by_type"].get(t)
                    if top:
                        L.append(f"Top answers, {name} prompts, {label} {cell}: " + "; ".join(f"{a} {n}" for a, n in top))
    L += ["", "## Other printed metrics and timing", "",
          "| Cell | Run | self multihop | multihop | satisfiability | antecedents F1 | consequents F1 | score s | s per generate call | wall s | peak GiB |", "|" + "---|" * 11]
    for cell, c in res["cells"].items():
        for e in c["ours"]:
            m = e["metrics"]
            L.append(f"| {cell} | {e['run']} | " + " | ".join(fmt(m.get(k)) for k in EXTRA) + f" | {e['score_s']} | {fmt(e['s_per_generate_call'])} | {e['wall_time_s']} | {e['peak_mem_gb']} |")
    L += [""]
    for cell, c in res["cells"].items():
        for e in c["ours"]:
            L.append(f"Top answers, {e['run']} {cell}: " + "; ".join(f"{a} {n}" for a, n in e["top_answers"]))
    L += ["", "## EntailmentBank (Table 17; 2,635 statements)", "",
          "| Source | labels | aff only | neg only | both | neither | aff as scored | printed trues | printed F1 (labels all 1) |", "|" + "---|" * 9]
    t17, t17b = res["paper_table17"], res["paper_table17_base"]
    if t17:
        L.append(f"| paper, {res['paper_row']} | [true, false] | {t17['true']} | {t17['false']} | | {t17['invalid_truefalse']} (invalid) | | | |")
        L.append(f"| paper, {res['paper_row']} | [yes, no] | {t17['yes']} | {t17['no']} | | {t17['invalid_yesno']} (invalid) | | | |")
    L.append(f"| paper, LLaMA-2-7B | [true, false] | {t17b['true']} | {t17b['false']} | | {t17b['invalid_truefalse']} (invalid) | | | |")
    L.append(f"| paper, LLaMA-2-7B | [yes, no] | {t17b['yes']} | {t17b['no']} | | {t17b['invalid_yesno']} (invalid) | | | |")
    for key in ("released", "ours", "base_v9"):
        e = res["entailmentbank"].get(key)
        if e:
            L.append(f"| {e['label']} | [{', '.join(e['labels'])}] | {e['aff_only']} | {e['neg_only']} | {e['both']} | {e['neither']} | {e['aff_as_scored']} | {e['printed_trues']} | {e['printed_f1']} |")
    for key in ("released", "ours"):
        e = res["entailmentbank"].get(key)
        if e:
            L.append(f"\nTop answers, EntailmentBank {e['label']}: " + "; ".join(f"{a} {n}" for a, n in e["top_answers"]))
    L += ["", "## Notes", ""] + [f"- {n}" for n in res["notes"]]
    return L


def all_summary(args):
    docs = [_read(p) for p in args.summaries]
    L = ["# 3.4 comparison, all Phase 3 checkpoints", "", "## BeliefBank, ours vs paper (Tables 6 to 13)", ""]
    L += ["| Variant | Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |", "|" + "---|" * 11]
    for d in docs:
        for cell, c in d["cells"].items():
            for e in c["ours"]:
                L.append(f"| {d['variant']} | {cell} | {c['table']} | ours {e['path'][0]} | " + " | ".join(fmt(e["metrics"][k]) for k in COLS + ["AVG"]) + " |")
                L.append(f"| | | | diff | " + " | ".join(fmt(e["diff"][k], "diff") for k in COLS + ["AVG"]) + " |")
            L.append(f"| {d['variant']} | {cell} | {c['table']} | paper {c['paper_row']} | " + " | ".join(fmt(c["paper"][k], "paper") for k in COLS + ["AVG"]) + " |")
    L += ["", "## EntailmentBank answer counts, ours vs paper (Table 17; 2,635 statements)", "",
          "| Variant | Source | labels | aff only | neg only | both | neither |", "|---|---|---|---|---|---|---|"]
    for d in docs:
        for key in ("released", "ours"):
            e = d["entailmentbank"].get(key)
            if e:
                L.append(f"| {d['variant']} | {e['label']} | [{', '.join(e['labels'])}] | {e['aff_only']} | {e['neg_only']} | {e['both']} | {e['neither']} |")
        if d.get("paper_table17"):
            t = d["paper_table17"]
            L.append(f"| {d['variant']} | paper {d['paper_row']} | [true, false] | {t['true']} | {t['false']} | | {t['invalid_truefalse']} |")
            L.append(f"| {d['variant']} | paper {d['paper_row']} | [yes, no] | {t['yes']} | {t['no']} | | {t['invalid_yesno']} |")
    write(args.out, {"variants": docs}, L)


def write(out, obj, lines):
    out = Path(out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(obj, indent=2) + "\n")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[write] {out.with_suffix('.json')} {out.with_suffix('.md')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("variant")
    v.add_argument("--variant", required=True, choices=["implication", "all", "negation"])
    v.add_argument("--runs", nargs="*", default=[], help="Path A run directories (scores.json inside); may be empty when a checkpoint has Path B runs only")
    v.add_argument("--path-b-runs", nargs="*", default=[], help="Path B run directories")
    v.add_argument("--eb-released", default=None)
    v.add_argument("--eb-ours", default=None)
    v.add_argument("--in-run-test", default=None, help="P3-train results JSON holding the in-run final test scores")
    v.add_argument("--in-run-commit", default=None, help="commit of the P3-train results file, printed next to its rows")
    v.add_argument("--check", default=None, help="check label written to the JSON and the title (default 3.3-<variant>)")
    v.add_argument("--read-against", default=None, help="path of the summary whose rows this one is to be read against (one line at the top)")
    v.add_argument("--reference-runs", nargs="*", default=[], help="run directories of other checkpoint runs to print next to ours, in the cells that have an ours row")
    v.add_argument("--reference-label", default="reference", help="row label for the --reference-runs rows (for example 'epoch 4 (3.3-all)')")
    v.add_argument("--classes-by-type", action="store_true", help="add the answer classes of fact and negated-fact prompts separately")
    v.add_argument("--out", required=True)
    a = sub.add_parser("all")
    a.add_argument("--summaries", nargs="+", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "variant":
        variant_summary(args)
    else:
        all_summary(args)


if __name__ == "__main__":
    main()
