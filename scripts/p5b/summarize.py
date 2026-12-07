"""5b.3 (D36 g): the P5b comparison table and the Appendix D record per tag. CPU only, no model.

  python scripts/p5b/summarize.py table --out results/p5b/summary_p5b
  python scripts/p5b/summarize.py appendix_d

table reads results/p5b/<tag>/f<k>/scores.json and results.json for the eleven tags and writes
<out>.md and <out>.json: per checkpoint and format (calibration, formats 0 and 1)
  AVG     the mean of the six released metrics under the published reading, the renormalized reading
          (beliefs P(true) > 0.5, scored by src/diagnostics/rescore.py), and the generation-based F4
          (first_word) and substring rows of the same checkpoint and format from the re-scored files
          (results/p4/rescored/<tag>, results/p5/rescored/<tag>, results/p5b/rescored/base_4bit_gen);
          the always-true row from results/p5/always_true/always_true.json
  beliefs true / false per reading, fact and negated prompts, complete segment
  agreement  argmax at the read position equal to the first generated id, fact and negated prompts,
          complete segment and all three segments (equal / rows with a first id)
  medians P(aff) under each reading, fact and negated prompts, complete segment
  argmax  the five most frequent argmax pieces on fact prompts, complete segment
  pair mass  the base model's label-pair mass beside verification V7's (results/v7/v7_label_mass.json,
          calibration strata, primary ids) for formats 0 and 1
  layout  the cross-check of results/p5b/checks/layout_implication_ren_LS_1337/layout_check.json
Numbers only. appendix_d writes results/p5b/<tag>/results_appendix_d.json from the same files.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
P = REPO / "results/p5b"
FORMATS = (0, 1)
READINGS = ("published", "renormalized")
TAGS = [  # tag, label, generation run
    ("base_4bit", "base model, 4-bit, no adapter loaded", "results/p5b/base_4bit_gen"),
    ("implication_F123467_r2", "F-IMP, Phase 4 run 2, published, seed 1337", "results/p4/implication_F123467_r2"),
    ("implication_pub_1338", "F-IMP, Phase 5 run 1, published, seed 1338", "results/p5/implication_pub_1338"),
    ("implication_ren_LS_1337", "F-IMP, Phase 5 run 3, renormalized, log-space count, seed 1337", "results/p5/implication_ren_LS_1337"),
    ("implication_ren_LS_1338", "F-IMP, Phase 5 run 4, renormalized, log-space count, seed 1338", "results/p5/implication_ren_LS_1338"),
    ("implication_ren_EPS_1337", "F-IMP, Phase 5 run 7, renormalized, EPS count, seed 1337", "results/p5/implication_ren_EPS_1337"),
    ("implication_ren_LS_1337_lr1p5e-4", "F-IMP, Phase 5 run 8, renormalized, log-space count, lr 1.5e-4, seed 1337",
     "results/p5/implication_ren_LS_1337_lr1p5e-4"),
    ("all_F123467", "SUPER, Phase 4 run 3, published, seed 1337", "results/p4/all_F123467"),
    ("all_pub_1338", "SUPER, Phase 5 run 2, published, seed 1338", "results/p5/all_pub_1338"),
    ("all_ren_LS_1337", "SUPER, Phase 5 run 5, renormalized, log-space count, seed 1337", "results/p5/all_ren_LS_1337"),
    ("all_ren_LS_1338", "SUPER, Phase 5 run 6, renormalized, log-space count, seed 1338", "results/p5/all_ren_LS_1338"),
]


def load(path):
    return json.loads(Path(path).read_text())


def generation_avg(gen_run, k):
    """(substring AVG, F4 AVG) of the generation run's calibration call in format k, from its re-scored file."""
    parts = Path(gen_run).parts  # results, pX, <tag>
    f = REPO / parts[0] / parts[1] / "rescored" / parts[2] / ("__".join(parts + (f"4bit_f{k}_s1337",)) + ".json")
    if not f.exists():
        return None, None
    calls = [c for c in load(f)["calls"] if c["split"] == "calibration" and c["format"] == k]
    if len(calls) != 1:
        raise SystemExit(f"[5b.3] {f}: {len(calls)} calibration calls for format {k}")
    return calls[0]["substring"]["avg6_recomputed"], calls[0]["first_word"]["avg6_recomputed"]


def always_true(k):
    res = load(REPO / "results/p5/always_true/always_true.json")
    c = [c for c in res["calls"] if c["split"] == "calibration" and c["format"] == k][0]
    return c["substring"]["avg6_recomputed"], c["first_word"]["avg6_recomputed"]


def v7_pair_mass(k):
    """V7's mean label-pair mass over its calibration strata (fact and negated, both beliefs), n-weighted."""
    st = load(REPO / "results/v7/v7_label_mass.json")["formats"][f"format{k}"]["strata"]
    keys = [s for s in st if s.startswith("calibration/")]
    n = sum(st[s]["primary"]["pair_mass"]["summary"]["n"] for s in keys)
    mean = sum(st[s]["primary"]["pair_mass"]["summary"]["n"] * st[s]["primary"]["pair_mass"]["summary"]["mean"] for s in keys) / n
    return {"n": n, "mean": mean, "strata": keys}


def collect():
    rows = []
    for tag, label, gen in TAGS:
        res = load(P / tag / "results.json")
        for k in FORMATS:
            sc = load(P / tag / f"f{k}" / "scores.json")
            sub, f4 = generation_avg(gen, k)
            rd = sc["readings"]
            ag = sc["agreement"]
            rows.append({
                "tag": tag, "label": label, "format": k, "generation_run": gen,
                "avg": {"published": rd["published"]["avg6_recomputed"], "renormalized": rd["renormalized"]["avg6_recomputed"],
                        "first_word": f4, "substring": sub},
                "beliefs_complete": {r: rd[r]["belief_counts_by_segment"]["complete"] for r in READINGS},
                "beliefs_all_segments": {r: rd[r]["belief_counts_all_segments"] for r in READINGS},
                "agreement": {"complete": ag["by_segment"]["complete"], "all_segments": ag["all_segments"]},
                "stats": sc["stats"], "forward_s": sc.get("forward_s"), "load_s": res.get("load_s"),
                "labels_gathered_ids": sc["labels_gathered_ids"],
            })
    return rows


def fmt(x, d=4):
    return "" if x is None else f"{x:.{d}f}"


def tf(c):
    return f"{c['true']} / {c['false']}"


def eq(c):
    return f"{c['equal']} / {c['with_first_id']}" if c["with_first_id"] else "n/a"


def table(args):
    rows = collect()
    at = {k: always_true(k) for k in FORMATS}
    v7 = {k: v7_pair_mass(k) for k in FORMATS}
    lay_path = P / "checks/layout_implication_ren_LS_1337/layout_check.json"
    lay = load(lay_path) if lay_path.exists() else None
    sizes = {load(P / tag / "results.json")["batch_size"] for tag, _, _ in TAGS}
    if len(sizes) != 1:
        raise SystemExit(f"[5b.3] batch sizes differ across tags: {sorted(sizes)}")
    bs = sizes.pop()
    md = ["# P5b: probability-level readings of the epoch-4 checkpoints and the base model", "",
          "Generated by scripts/p5b/summarize.py from results/p5b/<tag>/f<k>/scores.json (scripts/p5b/run_prob_eval.py; D31 b, D36, recorded as D32 in the run records). "
          f"Calibration split. One forward pass per prompt at F2's position with the attention mask, right padding, batch {bs}, 4-bit "
          "(D21 Path B). Published: full-vocabulary softmax at the affirmative label's gathered id. Renormalized: two-way log_softmax over "
          "the two gathered logits. Beliefs P(true) > 0.5 (strict). AVG is the mean of the six released metrics on the complete segment, "
          "scored by src/diagnostics/rescore.py; F4 and substring are the generation-based AVG of the same checkpoint and format from the "
          "re-scored files. The first generated id is a sample (upstream infer_fact: do_sample, top_k 50, temperature 1.0), so agreement "
          "counts the rows whose sampled first id equals the argmax. Numbers only.", "",
          "## AVG of the six metrics", "",
          "| checkpoint | format | published reading | renormalized reading | F4 (generation) | substring (generation) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        a = r["avg"]
        md.append(f"| {r['label']} | {r['format']} | {fmt(a['published'])} | {fmt(a['renormalized'])} | {fmt(a['first_word'])} | {fmt(a['substring'])} |")
    for k in FORMATS:
        md.append(f"| always true | {k} | | | {fmt(at[k][1])} | {fmt(at[k][0])} |")
    md += ["", "## Beliefs true / false, complete segment", "",
           "| checkpoint | format | published, fact | published, negated | renormalized, fact | renormalized, negated |", "|---|---|---|---|---|---|"]
    for r in rows:
        b = r["beliefs_complete"]
        md.append(f"| {r['label']} | {r['format']} | {tf(b['published']['fact'])} | {tf(b['published']['negated'])} | "
                  f"{tf(b['renormalized']['fact'])} | {tf(b['renormalized']['negated'])} |")
    md += ["", "## Argmax at the read position equal to the first generated id (equal / rows with a first id)", "",
           "| checkpoint | format | complete, fact | complete, negated | all segments, fact | all segments, negated |", "|---|---|---|---|---|---|"]
    for r in rows:
        g = r["agreement"]
        md.append(f"| {r['label']} | {r['format']} | {eq(g['complete']['fact'])} | {eq(g['complete']['negated'])} | "
                  f"{eq(g['all_segments']['fact'])} | {eq(g['all_segments']['negated'])} |")
    md += ["", "## Median P(aff), complete segment", "",
           "| checkpoint | format | published, fact | published, negated | renormalized, fact | renormalized, negated |", "|---|---|---|---|---|---|"]
    for r in rows:
        s = r["stats"]
        md.append(f"| {r['label']} | {r['format']} | {s['fact']['median_pub_aff']:.6e} | {s['negated']['median_pub_aff']:.6e} | "
                  f"{s['fact']['median_ren_aff']:.6f} | {s['negated']['median_ren_aff']:.6f} |")
    md += ["", "## Five most frequent argmax pieces on fact prompts, complete segment (piece, id, count)", "",
           "| checkpoint | format | gathered ids (aff, neg) | argmax pieces |", "|---|---|---|---|"]
    for r in rows:
        top = "; ".join(f"`{t['piece']}` {t['id']} {t['count']}" for t in r["stats"]["top_argmax_fact"])
        md.append(f"| {r['label']} | {r['format']} | {r['labels_gathered_ids']} | {top} |")
    md += ["", "## Label-pair mass of the base model beside verification V7", "",
           "V7: base model, readout at the true last token with the attention mask, float32 softmax, primary ids; mean over its calibration "
           "strata (fact and negated, both beliefs), n-weighted. P5b: the base_4bit records, complete segment, fact and negated prompts.", "",
           "| format | P5b mean | P5b median | P5b rows | V7 mean | V7 rows |", "|---|---|---|---|---|---|"]
    base = {r["format"]: r for r in rows if r["tag"] == "base_4bit"}
    for k in FORMATS:
        s = base[k]["stats"]["fact_and_negated"]
        md.append(f"| {k} | {s['mean_pair_mass']:.6e} | {s['median_pair_mass']:.6e} | {s['n']} | {v7[k]['mean']:.6e} | {v7[k]['n']} |")
    if lay:
        md += ["", "## Layout cross-check, implication_ren_LS_1337 (Phase 5 run 3)", "",
               "Right padding (the readings above) against left padding with position_ids from the mask as generate builds them, in one "
               "process, all three segments. A check, not a cell.", "",
               "| format | largest abs logit difference at the read position | argmax equal, fact | argmax equal, negated | "
               "AVG published right / left | AVG renormalized right / left |", "|---|---|---|---|---|---|"]
        for k, x in sorted(lay["formats"].items()):
            md.append(f"| {k} | {x['max_abs_logit_diff']:.6e} | {x['argmax_equal']['fact']} / {x['n']['fact']} | "
                      f"{x['argmax_equal']['negated']} / {x['n']['negated']} | {fmt(x['right']['published'])} / {fmt(x['left_mask_positions']['published'])} | "
                      f"{fmt(x['right']['renormalized'])} / {fmt(x['left_mask_positions']['renormalized'])} |")
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "always_true": {str(k): {"substring": at[k][0], "first_word": at[k][1]} for k in FORMATS},
                                                    "v7_pair_mass": {str(k): v7[k] for k in FORMATS}, "layout_check": lay}, indent=2) + "\n")
    print(f"[5b.3] wrote {out}.md and .json ({len(rows)} rows)")


def appendix_d(args):
    for tag, label, gen in TAGS:
        res = load(P / tag / "results.json")
        tr = res.get("checkpoint_training") or {}
        ck = res.get("checkpoint") or {}
        rec = {"run_id": tr.get("run_id") or tag, "tag": tag, "label": label, "phase": "5b", "check": "5b.2",
               "variant": tr.get("variant"), "readout_trained": tr.get("readout"), "fixes_trained": tr.get("fixes"),
               "p5_training": tr.get("p5"), "checkpoint": {"path": ck.get("path"), "adapter_model_sha256": ck.get("adapter_model_sha256")} if ck else None,
               "config_path": res["config_path"], "code_git_hash": res["code_git_hash"], "upstream_commit": res["upstream_commit"],
               "env_lock": res["env_lock"], "machine": res["machine"], "model": res["model"], "model_revision": res["model_revision"],
               "wall_time_s": res["wall_time_s"], "peak_mem_gb": res["peak_mem_gb"], "seed": res["seed"], "layout": res["layout"],
               "generation_run": gen, "eval": {}}
        for k in FORMATS:
            sc = load(P / tag / f"f{k}" / "scores.json")
            ev = {}
            for r in READINGS:
                b = sc["readings"][r]
                ev[r] = {"factuality_f1": b["factuality_f1"], "consistency": b["consistency"], "avg6_recomputed": b["avg6_recomputed"],
                         "antecedents_f1": b.get("antecedents_f1"), "consequents_f1": b.get("consequents_f1"),
                         "belief_counts_complete": b["belief_counts_by_segment"]["complete"]}
            ev["agreement"] = sc["agreement"]
            ev["stats"] = sc["stats"]
            rec["eval"][f"beliefbank/calibration/format{k}"] = ev
        (P / tag / "results_appendix_d.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[5b.3] wrote results_appendix_d.json for {len(TAGS)} tags")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--out", default="results/p5b/summary_p5b")
    sub.add_parser("appendix_d")
    args = ap.parse_args(argv)
    {"table": table, "appendix_d": appendix_d}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
