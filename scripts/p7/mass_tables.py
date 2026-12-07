"""7.0 (D38 e, D39 f): label-pair mass and argmax pieces by the belief held, from stored per-prompt records.
CPU only, no model.

  python scripts/p7/mass_tables.py --out results/p7/mass_records

Sources (each record carries pair_mass = P(aff) + P(neg) under the full-vocabulary softmax at F2's
position, ren_aff = the renormalized P(true) and the argmax piece at that position):
  BeliefBank  results/p5b/<tag>/f<k>/records.jsonl.gz, calibration, formats 0 and 1, complete segment,
              split by prompt kind (fact, negated); the eleven P5b checkpoints, and the P7 checkpoints
              when their records exist (results/p7/eval/<tag>/prob/f<k>/records.jsonl.gz)
  Mondo       results/p6/eval/<job>/prob_f<k>/records.jsonl.gz, the sixteen corrected 6.6 jobs (and the P7
              Mondo jobs when present), split by statement kind and label
Belief: renormalized P(true) > 0.5 (strict) is "true", otherwise "false". Per checkpoint, format, kind and
belief: rows, median label-pair mass, and the five most frequent argmax pieces with counts. Numbers only.
"""
import argparse
import csv
import gzip
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

BB = [  # tag, label, records directory
    ("base_4bit", "base model", "results/p5b/base_4bit"),
    ("implication_F123467_r2", "F-IMP published 1337 (P4 run 2)", "results/p5b/implication_F123467_r2"),
    ("implication_pub_1338", "F-IMP published 1338 (P5 run 1)", "results/p5b/implication_pub_1338"),
    ("implication_ren_LS_1337", "F-IMP renormalized 1337 (P5 run 3)", "results/p5b/implication_ren_LS_1337"),
    ("implication_ren_LS_1338", "F-IMP renormalized 1338 (P5 run 4)", "results/p5b/implication_ren_LS_1338"),
    ("implication_ren_EPS_1337", "F-IMP renormalized EPS 1337 (P5 run 7)", "results/p5b/implication_ren_EPS_1337"),
    ("implication_ren_LS_1337_lr1p5e-4", "F-IMP renormalized lr 1.5e-4 (P5 run 8)", "results/p5b/implication_ren_LS_1337_lr1p5e-4"),
    ("all_F123467", "SUPER published 1337 (P4 run 3)", "results/p5b/all_F123467"),
    ("all_pub_1338", "SUPER published 1338 (P5 run 2)", "results/p5b/all_pub_1338"),
    ("all_ren_LS_1337", "SUPER renormalized 1337 (P5 run 5)", "results/p5b/all_ren_LS_1337"),
    ("all_ren_LS_1338", "SUPER renormalized 1338 (P5 run 6)", "results/p5b/all_ren_LS_1338"),
    ("implication_mass_1337", "F-IMP two-label vocabulary 1337 (P7)", "results/p7/eval/implication_mass_1337/prob"),
    ("all_mass_1337", "SUPER two-label vocabulary 1337 (P7)", "results/p7/eval/all_mass_1337/prob"),
    ("implication_mass_1338", "F-IMP two-label vocabulary 1338 (P7, D41)", "results/p7/eval/implication_mass_1338/prob"),
    ("all_mass_1338", "SUPER two-label vocabulary 1338 (P7, D41)", "results/p7/eval/all_mass_1338/prob"),
]
MONDO = ["base_4bit", "p3_implication", "p3_all", "p3_negation", "p4_implication_F1", "p4_implication_F123467_r2", "p4_all_F123467",
         "p4_implication_ctrl1338", "implication_pub_1338", "all_pub_1338", "implication_ren_LS_1337", "implication_ren_LS_1338",
         "all_ren_LS_1337", "all_ren_LS_1338", "implication_ren_EPS_1337", "implication_ren_LS_1337_lr1p5e-4"]
MONDO_P7 = {"implication_mass_1337": "results/p7/eval/implication_mass_1337/mondo", "all_mass_1337": "results/p7/eval/all_mass_1337/mondo",
            "implication_mass_1338": "results/p7/eval/implication_mass_1338/mondo", "all_mass_1338": "results/p7/eval/all_mass_1338/mondo"}
STATEMENTS = "data/derived/ontology/statements_mondo.tsv"


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(records, key):
    """{(group, belief): {rows, median_pair_mass, top}} for records grouped by key(record)."""
    groups = {}
    for r in records:
        belief = "true" if r["ren_aff"] > 0.5 else "false"
        groups.setdefault((key(r), belief), []).append(r)
    out = {}
    for (g, b), rs in sorted(groups.items()):
        top = Counter(r["argmax_piece"] for r in rs).most_common(5)
        out[f"{g}|{b}"] = {"group": g, "belief": b, "rows": len(rs), "median_pair_mass": statistics.median(r["pair_mass"] for r in rs),
                           "top_argmax": [[p, n] for p, n in top]}
    return out


def beliefbank(root):
    res = {}
    for tag, label, d in BB:
        base = root / d
        if not (base / "f0" / "records.jsonl.gz").exists():
            continue
        res[tag] = {"label": label, "formats": {}}
        for k in (0, 1):
            recs = [r for r in read_gz(base / f"f{k}" / "records.jsonl.gz") if r["segment"] == "complete"]
            res[tag]["formats"][str(k)] = summarize(recs, lambda r: r["kind"])
    return res


def mondo(root):
    with open(root / STATEMENTS, newline="") as f:
        kind = {s["statement_id"]: f"{s['kind']}/{s['label']}" for s in csv.DictReader(f, delimiter="\t")}
    res = {}
    dirs = [(j, root / "results/p6/eval" / j) for j in MONDO] + [(j, root / d) for j, d in MONDO_P7.items()]
    for job, base in dirs:
        if not (base / "prob_f0" / "records.jsonl.gz").exists():
            continue
        res[job] = {"formats": {}}
        for k in (0, 1):
            recs = read_gz(base / f"prob_f{k}" / "records.jsonl.gz")
            res[job]["formats"][str(k)] = summarize(recs, lambda r: kind[r["statement_id"]])
    return res


def pieces(top):
    return "; ".join(f"`{p}` {n}" for p, n in top)


def markdown(bb, mo):
    md = ["# Label-pair mass and argmax pieces by the belief held (7.0)", "",
          "Generated by scripts/p7/mass_tables.py from the stored per-prompt records (P5b: results/p5b/<tag>/f<k>/records.jsonl.gz, "
          "complete segment; Mondo: results/p6/eval/<job>/prob_f<k>/records.jsonl.gz). Belief: renormalized P(true) > 0.5. Label-pair mass: "
          "P(affirmative) + P(negative) under the full-vocabulary softmax at F2's position. Numbers only.", "",
          "## BeliefBank, calibration", "",
          "| checkpoint | format | prompts | belief | rows | median pair mass | five most frequent argmax pieces |", "|---|---|---|---|---|---|---|"]
    for tag, v in bb.items():
        for k, cells in v["formats"].items():
            for c in cells.values():
                md.append(f"| {v['label']} | {k} | {c['group']} | {c['belief']} | {c['rows']} | {c['median_pair_mass']:.6f} | {pieces(c['top_argmax'])} |")
    md += ["", "## Mondo statements", "",
           "| job | format | statements | belief | rows | median pair mass | five most frequent argmax pieces |", "|---|---|---|---|---|---|---|"]
    for job, v in mo.items():
        for k, cells in v["formats"].items():
            for c in cells.values():
                md.append(f"| {job} | {k} | {c['group']} | {c['belief']} | {c['rows']} | {c['median_pair_mass']:.6f} | {pieces(c['top_argmax'])} |")
    return md


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/p7/mass_records")
    args = ap.parse_args(argv)
    bb, mo = beliefbank(REPO), mondo(REPO)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(markdown(bb, mo)) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"beliefbank": bb, "mondo": mo}, indent=1) + "\n")
    print(f"[7.0] wrote {out}.md and .json: {len(bb)} BeliefBank checkpoints, {len(mo)} Mondo jobs")


if __name__ == "__main__":
    main()
