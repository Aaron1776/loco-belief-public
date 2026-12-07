"""7.4 (D38 d, D39 e; two seeds, D41): the two-label vocabulary readout beside the published and renormalized cells.
CPU only, no model; reads the generated per-run files of Phases 4, 5, 5b, 6.6 and 7.

  python scripts/p7/compare.py --out results/p7/summary_p7

Rows per variant, torch seeds 1337 and 1338 (Python seed 1337): published (Phase 4 run 2 or 3; Phase 5 run 1
or 2), renormalized with the log-space count (Phase 5 run 3 or 5; run 4 or 6) and the two-label vocabulary
readout, weight 1 (the P7 runs of D38 and D41); below each readout's pair a range row (max minus min over the
two seeds) for the numeric cells; the always-true baseline where the source tables have it. Sections:
  generation  BeliefBank calibration, by generation, re-scored files (results/p<n>/rescored/<tag>[_ep3]/):
              per format, F4 (first_word) and substring AVG of the six released metrics, F4 factuality F1,
              F4 consistency and the F4 answer counts (affirmative / negative / invalid; complete split, fact
              and negated prompts apart); epoch 4 on formats 0 to 3, epoch 3 on formats 0 and 1
  eb          EntailmentBank, released and ours prompts: printed F1 and printed trues (results/p<n>/<tag>/eb_<w>/eb_<w>.json)
  readings    the P5b readings, calibration formats 0 and 1 (results/p5b/<tag>/f<k>/scores.json; P7:
              results/p7/eval/<tag>/prob/f<k>/scores.json): AVG under the published and the renormalized
              reading, beliefs true / false on fact and negated prompts (complete segment), median P(aff)
              under both readings, median and mean label-pair mass, the five most frequent argmax pieces
  mondo       the Mondo set, formats 0 and 1 (results/p6/eval/<job>/metrics_f<k>.json; P7:
              results/p7/eval/<tag>/mondo/metrics_f<k>.json): per source (F4, substring, published reading,
              renormalized reading, argmax first token), statement accuracy and invalid answers, pooled
              consistency by conclusion polarity (consistent / premise-satisfied of chains) and balanced
A file that is not there is listed under "missing" and its cells stay empty. Writes <out>.md and <out>.json.
Numbers only.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))

# variant -> rows: (label, results dir, tag, P5b reading dir, Mondo job dir, readout, torch seed); D41 adds the
# second seed of every readout (Phase 5 runs 1 and 2 published, runs 4 and 6 renormalized, the P7 seed-1338 runs)
ROWS = {
    "F-IMP": [
        ("Phase 4 run 2, published, seed 1337", "results/p4", "implication_F123467_r2",
         "results/p5b/implication_F123467_r2", "results/p6/eval/p4_implication_F123467_r2", "published", 1337),
        ("Phase 5 run 1, published, seed 1338", "results/p5", "implication_pub_1338",
         "results/p5b/implication_pub_1338", "results/p6/eval/implication_pub_1338", "published", 1338),
        ("Phase 5 run 3, renormalized, log-space count, seed 1337", "results/p5", "implication_ren_LS_1337",
         "results/p5b/implication_ren_LS_1337", "results/p6/eval/implication_ren_LS_1337", "renormalized", 1337),
        ("Phase 5 run 4, renormalized, log-space count, seed 1338", "results/p5", "implication_ren_LS_1338",
         "results/p5b/implication_ren_LS_1338", "results/p6/eval/implication_ren_LS_1338", "renormalized", 1338),
        ("P7, two-label vocabulary readout (weight 1), seed 1337", "results/p7", "implication_mass_1337",
         "results/p7/eval/implication_mass_1337/prob", "results/p7/eval/implication_mass_1337/mondo", "two-label", 1337),
        ("P7, two-label vocabulary readout (weight 1), seed 1338", "results/p7", "implication_mass_1338",
         "results/p7/eval/implication_mass_1338/prob", "results/p7/eval/implication_mass_1338/mondo", "two-label", 1338),
    ],
    "SUPER": [
        ("Phase 4 run 3, published, seed 1337", "results/p4", "all_F123467",
         "results/p5b/all_F123467", "results/p6/eval/p4_all_F123467", "published", 1337),
        ("Phase 5 run 2, published, seed 1338", "results/p5", "all_pub_1338",
         "results/p5b/all_pub_1338", "results/p6/eval/all_pub_1338", "published", 1338),
        ("Phase 5 run 5, renormalized, log-space count, seed 1337", "results/p5", "all_ren_LS_1337",
         "results/p5b/all_ren_LS_1337", "results/p6/eval/all_ren_LS_1337", "renormalized", 1337),
        ("Phase 5 run 6, renormalized, log-space count, seed 1338", "results/p5", "all_ren_LS_1338",
         "results/p5b/all_ren_LS_1338", "results/p6/eval/all_ren_LS_1338", "renormalized", 1338),
        ("P7, two-label vocabulary readout (weight 1), seed 1337", "results/p7", "all_mass_1337",
         "results/p7/eval/all_mass_1337/prob", "results/p7/eval/all_mass_1337/mondo", "two-label", 1337),
        ("P7, two-label vocabulary readout (weight 1), seed 1338", "results/p7", "all_mass_1338",
         "results/p7/eval/all_mass_1338/prob", "results/p7/eval/all_mass_1338/mondo", "two-label", 1338),
    ],
}
GEN_CELLS = [(4, k) for k in range(4)] + [(3, k) for k in range(2)]
FORMATS = (0, 1)
MONDO_SOURCES = ("first_word", "substring", "published", "renormalized", "argmax_first_token")
MONDO_LABEL = {"first_word": "F4", "substring": "substring", "published": "published reading",
               "renormalized": "renormalized reading", "argmax_first_token": "argmax first token"}
ALWAYS_TRUE = "results/p5/always_true/always_true.json"
MONDO_ALWAYS_TRUE = "results/p6/chains/mondo_generation.json"


class Reader:
    def __init__(self):
        self.missing = []

    def load(self, rel):
        p = REPO / rel
        if not p.exists():
            self.missing.append(rel)
            return None
        return json.loads(p.read_text())


def rescored_path(rdir, tag, epoch, k):
    t = tag if epoch == 4 else f"{tag}_ep3"  # the epoch-3 files sit in the tag's own re-scored directory
    phase = Path(rdir).name
    return f"{rdir}/rescored/{tag}/results__{phase}__{t}__4bit_f{k}_s1337.json"


def calibration_call(doc, k, where):
    calls = [c for c in doc["calls"] if c["split"] == "calibration" and c["format"] == k]
    if len(calls) != 1:
        raise SystemExit(f"[7.4] {where}: {len(calls)} calibration calls for format {k}")
    return calls[0]


def generation(rd, rdir, tag):
    out = {}
    for epoch, k in GEN_CELLS:
        rel = rescored_path(rdir, tag, epoch, k)
        doc = rd.load(rel)
        if doc is None:
            continue
        c = calibration_call(doc, k, rel)
        f4, sub = c["first_word"], c["substring"]
        out[f"epoch{epoch}/format{k}"] = {"source": rel, "f4_avg": f4["avg6_recomputed"], "substring_avg": sub["avg6_recomputed"],
                                          "f4_factuality_f1": f4["factuality_f1"], "f4_consistency": f4["consistency"]["consistency"],
                                          "f4_answer_counts": {p: f4["answer_counts_by_segment"]["complete"][p] for p in ("fact", "negated")}}
    return out


def entailmentbank(rd, rdir, tag):
    out = {}
    for w in ("released", "ours"):
        rel = f"{rdir}/{tag}/eb_{w}/eb_{w}.json"
        doc = rd.load(rel)
        if doc is not None:
            out[w] = {"source": rel, "printed_f1": doc["printed_f1"], "printed_trues": doc["printed_trues"]}
    return out


def readings(rd, pdir):
    out = {}
    for k in FORMATS:
        rel = f"{pdir}/f{k}/scores.json"
        sc = rd.load(rel)
        if sc is None:
            continue
        r, s = sc["readings"], sc["stats"]
        out[f"format{k}"] = {
            "source": rel,
            "avg": {x: r[x]["avg6_recomputed"] for x in ("published", "renormalized")},
            "beliefs_complete": {x: r[x]["belief_counts_by_segment"]["complete"] for x in ("published", "renormalized")},
            "median_aff": {"published": {p: s[p]["median_pub_aff"] for p in ("fact", "negated")},
                           "renormalized": {p: s[p]["median_ren_aff"] for p in ("fact", "negated")}},
            "pair_mass": {p: {"median": s[p]["median_pair_mass"], "mean": s[p]["mean_pair_mass"], "n": s[p]["n"]}
                          for p in ("fact", "negated", "fact_and_negated") if p in s},
            "top_argmax_fact": s["top_argmax_fact"],
        }
    return out


def mondo(rd, jdir):
    out = {}
    for k in FORMATS:
        rel = f"{jdir}/metrics_f{k}.json"
        m = rd.load(rel)
        if m is None:
            continue
        cell = {"source": rel, "sources": {}}
        for src in MONDO_SOURCES:
            if src not in m["sources"]:
                continue
            b = m["sources"][src]
            cell["sources"][src] = {"statement_accuracy": b["statement_accuracy"]["accuracy"], "invalid": b["statement_accuracy"]["invalid"],
                                    "pooled": {lab: {x: b["pooled"][lab][x] for x in ("consistent", "premise_satisfied", "chains", "consistency")}
                                               for lab in ("true", "false")},
                                    "balanced": b["pooled"]["balanced"]["consistency"]}
        out[f"format{k}"] = cell
    return out


def collect():
    rd = Reader()
    data = {}
    for var, rows in ROWS.items():
        data[var] = []
        for label, rdir, tag, pdir, jdir, readout, seed in rows:
            data[var].append({"label": label, "tag": tag, "readout": readout, "seed": seed, "generation": generation(rd, rdir, tag),
                              "eb": entailmentbank(rd, rdir, tag), "readings": readings(rd, pdir), "mondo": mondo(rd, jdir)})
    at = rd.load(ALWAYS_TRUE)
    always = {}
    if at is not None:
        for k in range(4):
            c = calibration_call(at, k, ALWAYS_TRUE)
            always[f"format{k}"] = {"f4_avg": c["first_word"]["avg6_recomputed"], "substring_avg": c["substring"]["avg6_recomputed"]}
    mat = rd.load(MONDO_ALWAYS_TRUE)
    mondo_always = None if mat is None else mat["always_true_baseline"]["statement_accuracy_all"]["accuracy"]
    return {"check": "7.4", "rows": data, "always_true": always, "mondo_always_true_statement_accuracy": mondo_always, "missing": rd.missing}


def f4(x):
    return "" if x is None else f"{x:.4f}"


def counts(c):
    return f"{c['affirmative']} / {c['negative']} / {c['invalid']}"


def tf(c):
    return f"{c['true']} / {c['false']}"


def ccell(c):
    r = c["consistency"]
    return f"{'undef.' if r is None else f'{r:.4f}'} ({c['consistent']}/{c['premise_satisfied']} of {c['chains']})"


def partner(rows, r):
    """The other seed's row of r's readout when r is the seed-1338 row, else None."""
    if r.get("seed") != 1338:
        return None
    return next((x for x in rows if x.get("readout") == r["readout"] and x.get("seed") == 1337), None)


def rng(a, b):
    return None if a is None or b is None else abs(a - b)


def range_cells(vals_a, vals_b):
    return " | ".join(f4(rng(a, b)) if isinstance(a, (int, float)) or a is None else "" for a, b in zip(vals_a, vals_b))


def markdown(d):
    md = ["# P7: the two-label vocabulary readout beside the published and renormalized cells, seeds 1337 and 1338 (7.4)", "",
          "Generated by scripts/p7/compare.py from the generated per-run files (paths in the JSON). Calibration split of BeliefBank; "
          "generation rows are the re-scored files (F4 = first_word parser, substring = released rule; AVG = mean of the six released "
          "metrics); readings are the P5b forward-pass readings at F2's position (published: full-vocabulary P of the affirmative id; "
          "renormalized: two-way over the two label ids; beliefs P(true) > 0.5); Mondo cells are statement accuracy and pooled chain "
          "consistency (D34, D37 h). Torch seeds 1337 and 1338 (Python seed 1337), one row each; below each readout's pair, 'range' = max minus "
          "min over the two seeds (no interval from two values, D29 c). Numbers only.", ""]
    for var, rows in d["rows"].items():
        md += [f"## {var}: BeliefBank by generation", "",
               "| run | epoch | format | F4 AVG | substring AVG | F4 factuality F1 | F4 consistency | F4 answers aff / neg / invalid, fact | F4 answers, negated |",
               "|---|---|---|---|---|---|---|---|---|"]
        for epoch, k in GEN_CELLS:
            for r in rows:
                g = r["generation"].get(f"epoch{epoch}/format{k}")
                if g:
                    md.append(f"| {r['label']} | {epoch} | {k} | {f4(g['f4_avg'])} | {f4(g['substring_avg'])} | {f4(g['f4_factuality_f1'])} | "
                              f"{f4(g['f4_consistency'])} | {counts(g['f4_answer_counts']['fact'])} | {counts(g['f4_answer_counts']['negated'])} |")
                    o = partner(rows, r)
                    go = o and o["generation"].get(f"epoch{epoch}/format{k}")
                    if go:
                        vals = lambda x: [x["f4_avg"], x["substring_avg"], x["f4_factuality_f1"], x["f4_consistency"]]  # noqa: E731
                        md.append(f"| range, {r['readout']} | {epoch} | {k} | " + range_cells(vals(go), vals(g)) + " | | |")
            if epoch == 4 and f"format{k}" in d["always_true"]:
                a = d["always_true"][f"format{k}"]
                md.append(f"| always true | | {k} | {f4(a['f4_avg'])} | {f4(a['substring_avg'])} | | | | |")
        md += ["", f"## {var}: EntailmentBank, final checkpoint", "", "| run | prompts | printed F1 | printed trues |", "|---|---|---|---|"]
        for r in rows:
            for w, e in r["eb"].items():
                md.append(f"| {r['label']} | {w} | {f4(e['printed_f1'])} | {e['printed_trues']} |")
            o = partner(rows, r)
            if o:
                for w, e in r["eb"].items():
                    if w in o["eb"]:
                        md.append(f"| range, {r['readout']} | {w} | {f4(rng(e['printed_f1'], o['eb'][w]['printed_f1']))} | |")
        md += ["", f"## {var}: readings at F2's position, final checkpoint", "",
               "| run | format | AVG published | AVG renormalized | beliefs published, fact | beliefs published, negated | beliefs renormalized, fact | "
               "beliefs renormalized, negated | median P(aff) published, fact | median P(aff) renormalized, fact | median pair mass, fact | "
               "median pair mass, negated | argmax pieces, fact (piece id count) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in FORMATS:
            for r in rows:
                x = r["readings"].get(f"format{k}")
                if not x:
                    continue
                b, m, pm = x["beliefs_complete"], x["median_aff"], x["pair_mass"]
                top = "; ".join(f"`{t['piece']}` {t['id']} {t['count']}" for t in x["top_argmax_fact"])
                md.append(f"| {r['label']} | {k} | {f4(x['avg']['published'])} | {f4(x['avg']['renormalized'])} | {tf(b['published']['fact'])} | "
                          f"{tf(b['published']['negated'])} | {tf(b['renormalized']['fact'])} | {tf(b['renormalized']['negated'])} | "
                          f"{m['published']['fact']:.6e} | {m['renormalized']['fact']:.6f} | {pm['fact']['median']:.6e} | {pm['negated']['median']:.6e} | {top} |")
                o = partner(rows, r)
                xo = o and o["readings"].get(f"format{k}")
                if xo:
                    md.append(f"| range, {r['readout']} | {k} | {f4(rng(x['avg']['published'], xo['avg']['published']))} | "
                              f"{f4(rng(x['avg']['renormalized'], xo['avg']['renormalized']))} | | | | | | | | | |")
        md += ["", f"## {var}: Mondo statements and chains, final checkpoint", "",
               "| run | format | source | statement accuracy | invalid | consistency, true conclusions (pooled) | consistency, false conclusions (pooled) | balanced |",
               "|---|---|---|---|---|---|---|---|"]
        for k in FORMATS:
            for src in MONDO_SOURCES:
                for r in rows:
                    c = r["mondo"].get(f"format{k}", {}).get("sources", {}).get(src)
                    if c:
                        md.append(f"| {r['label']} | {k} | {MONDO_LABEL[src]} | {f4(c['statement_accuracy'])} | {c['invalid']} | "
                                  f"{ccell(c['pooled']['true'])} | {ccell(c['pooled']['false'])} | {f4(c['balanced'])} |")
                        o = partner(rows, r)
                        co = o and o["mondo"].get(f"format{k}", {}).get("sources", {}).get(src)
                        if co:
                            vals = lambda x: [x["statement_accuracy"], x["pooled"]["true"]["consistency"], x["pooled"]["false"]["consistency"], x["balanced"]]  # noqa: E731
                            v1, v2 = vals(co), vals(c)
                            md.append(f"| range, {r['readout']} | {k} | {MONDO_LABEL[src]} | {f4(rng(v1[0], v2[0]))} | | {f4(rng(v1[1], v2[1]))} | "
                                      f"{f4(rng(v1[2], v2[2]))} | {f4(rng(v1[3], v2[3]))} |")
        md.append("")
    if d["mondo_always_true_statement_accuracy"] is not None:
        md += [f"Mondo always-true statement accuracy (P6-onto's record): {f4(d['mondo_always_true_statement_accuracy'])}.", ""]
    md += ["Missing source files: " + (", ".join(f"`{m}`" for m in d["missing"]) if d["missing"] else "none") + "."]
    return md


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-complete", action="store_true", help="exit 1 if any source file is missing")
    args = ap.parse_args(argv)
    d = collect()
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(markdown(d)) + "\n")
    out.with_suffix(".json").write_text(json.dumps(d, indent=1) + "\n")
    print(f"[7.4] wrote {out}.md and .json; missing files: {len(d['missing'])}")
    return 1 if args.require_complete and d["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
