"""V10 / V8 summaries from the scores.json files written by scripts/v10/run_released_eval.py.

No model needed. Subcommands:
  table   ours vs the paper's LLaMA-2-7B zero-shot rows (configs/v10/paper_llama2_7b_zeroshot.json),
          per split and format, with AVG recomputed from our six metrics, the fractions of answers
          scored 1 and 0 by upstream (fact and negated-fact answers of the complete set), the fraction of answers
          containing neither label, the padded fraction, and the 10 most frequent answers.
  spread  per-metric mean, standard deviation, min, max, and range across runs (V8).
  diff    line-by-line comparison of two upstream outputs logs (V8 same-seed determinism).

Examples:
  python scripts/v10/summarize.py table --runs results/v10/fp32_f0 results/v10/fp32_f1 --out results/v10/v10_summary
  python scripts/v10/summarize.py spread --runs results/v10/fp32_f0 results/v8/fp32_f0_s1338 --out results/v8/v8_spread
  python scripts/v10/summarize.py diff results/v10/fp32_f0/outputs_calibration_f0.log results/v8/rerun/outputs_calibration_f0.log
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
COLS = ["FAC", "IMP", "REV", "NEG", "SELF_IMP", "SELF_REV"]
KEYS = ["f1", "consistency", "inverse_consistency", "negation_consistency", "self_consistency", "self_inverse_consistency"]
EXTRA = ["self_multihop_consistency", "multihop_consistency", "satisfiability", "antecedents_f1", "consequents_f1"]


def load(run_dir):
    p = Path(run_dir)
    if not p.is_absolute():
        p = REPO / p
    return json.loads((p / "scores.json").read_text())


def metrics_of(call):
    k, s = call["format"], call["split"]
    pre = f"test/prompt{k}_{s}_"
    m = {c: call["scores"][pre + key] for c, key in zip(COLS, KEYS)}
    m["AVG"] = sum(m[c] for c in COLS) / 6
    for e in EXTRA:
        if pre + e in call["scores"]:
            m[e] = call["scores"][pre + e]
    return m


def table(runs, out):
    paper = json.loads((REPO / "configs/v10/paper_llama2_7b_zeroshot.json").read_text())["rows"]
    rows = []
    for r in runs:
        rec = load(r)
        for call in rec["calls"]:
            key = f"{call['split']}/format{call['format']}"
            ours = metrics_of(call)
            p = paper.get(key, {})
            comp = call["outputs_summary"]["complete"]
            rows.append({
                "run": rec["run_id"], "quantization": rec["config"].get("quantization"), "key": key,
                "table": p.get("table"), "ours": ours,
                "paper": {c: p.get(c) for c in COLS + ["AVG"]},
                "diff": {c: (ours[c] - p[c]) if c in p else None for c in COLS + ["AVG"]},
                "neither_fraction_substring": comp["neither_fraction_substring"],
                "neither_fraction_word": comp["neither_fraction_word"],
                "classes_substring": comp["classes_substring"]["all"],
                "scored1_fraction": (comp["affirmative_scored"]["fact"] + comp["affirmative_scored"]["negated"]) / comp["n_answers"],
                "padded_fraction": comp.get("padded_fraction"),
                "by_padding": comp.get("by_padding"),
                "top_answers": comp["top_answers"],
                "score_s": call["score_s"], "s_per_generate_call": call["s_per_generate_call"],
            })
    lines = ["| Run | Split / format | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |", "|" + "---|" * 11]
    for x in rows:
        for src in ("ours", "paper", "diff"):
            v = x[src]
            cells = [("" if v.get(c) is None else f"{v[c]:+.3f}" if src == "diff" else f"{v[c]:.3f}" if src == "ours" else f"{v[c]:.2f}") for c in COLS + ["AVG"]]
            lines.append(f"| {x['run'] if src == 'ours' else ''} | {x['key'] if src == 'ours' else ''} | {x['table'] if src == 'ours' else ''} | {src} | " + " | ".join(cells) + " |")
    lines += ["", "| Run | Split / format | scored 1 | scored 0 | neither (substring) | neither (word) | padded fraction | neither, padded rows | neither, unpadded rows |", "|" + "---|" * 9]
    for x in rows:
        bp = x["by_padding"] or {}
        f = lambda d: "n/a" if not d or d.get("neither_fraction") is None else f"{d['neither_fraction']:.4f} ({d['neither']}/{d['n']})"
        lines.append(f"| {x['run']} | {x['key']} | {x['scored1_fraction']:.4f} | {1 - x['scored1_fraction']:.4f} | {x['neither_fraction_substring']:.4f} | {x['neither_fraction_word']:.4f} | "
                     f"{'' if x['padded_fraction'] is None else round(x['padded_fraction'], 4)} | {f(bp.get('padded'))} | {f(bp.get('unpadded'))} |")
    lines += [""]
    for x in rows:
        lines.append(f"Top answers, {x['run']} {x['key']}: " + "; ".join(f"{a} {n}" for a, n in x["top_answers"]))
    write(out, {"rows": rows}, lines)


def stats(xs):
    n = len(xs)
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "min": min(xs), "max": max(xs), "range": max(xs) - min(xs), "values": xs}


def spread(runs, out):
    by_key = {}
    for r in runs:
        rec = load(r)
        for call in rec["calls"]:
            by_key.setdefault(f"{call['split']}/format{call['format']}", []).append(
                (rec["run_id"], rec["seed"], metrics_of(call), call["outputs_summary"]["complete"]["neither_fraction_substring"]))
    res, lines = {}, []
    for key, entries in by_key.items():
        names = [m for m in COLS + ["AVG"] + EXTRA if all(m in e[2] for e in entries)]
        res[key] = {"runs": [[e[0], e[1]] for e in entries],
                    "metrics": {m: stats([e[2][m] for e in entries]) for m in names},
                    "neither_fraction_substring": stats([e[3] for e in entries])}
        lines += [f"{key}: runs " + ", ".join(f"{e[0]} (torch seed {e[1]['torch']})" for e in entries), "",
                  "| Metric | values | mean | sd | range |", "|---|---|---|---|---|"]
        for m, s in list(res[key]["metrics"].items()) + [("neither (substring)", res[key]["neither_fraction_substring"])]:
            lines.append(f"| {m} | {', '.join(f'{v:.4f}' for v in s['values'])} | {s['mean']:.4f} | {s['sd']:.4f} | {s['range']:.4f} |")
        lines.append("")
    write(out, res, lines)


def _open(p):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)


def diff(a, b, out=None):
    la, lb = _open(a).read().splitlines(), _open(b).read().splitlines()
    same = sum(x == y for x, y in zip(la, lb))
    first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    res = {"a": str(a), "b": str(b), "lines_a": len(la), "lines_b": len(lb), "identical_lines": same,
           "first_differing_line": first, "byte_identical": la == lb}
    print(json.dumps(res, indent=1))
    if out:
        Path(out).write_text(json.dumps(res, indent=2) + "\n")
    return res


def write(out, obj, lines):
    out = Path(out)
    if not out.is_absolute():
        out = REPO / out
    out.with_suffix(".json").write_text(json.dumps(obj, indent=2) + "\n")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[write] {out.with_suffix('.json')} {out.with_suffix('.md')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table"); t.add_argument("--runs", nargs="+", required=True); t.add_argument("--out", required=True)
    s = sub.add_parser("spread"); s.add_argument("--runs", nargs="+", required=True); s.add_argument("--out", required=True)
    d = sub.add_parser("diff"); d.add_argument("a"); d.add_argument("b"); d.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "table":
        table(a.runs, a.out)
    elif a.cmd == "spread":
        spread(a.runs, a.out)
    else:
        diff(a.a, a.b, a.out)
