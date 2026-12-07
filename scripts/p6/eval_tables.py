"""6.6.3 (D37 i): the Phase 6.6 tables and the Appendix D record per job. CPU only, no model.

  python scripts/p6/eval_tables.py all [--root results/p6/eval]

Reads <root>/<job>/metrics_f<k>.json and results.json and writes
  <root>/summary_p6.{md,json} per job and format (the JSON gzipped above 500 KB): statement accuracy (all, by kind and label, invalid),
                                D34 consistency per depth and pooled (D37 h) by polarity with the
                                premise-satisfied and chain counts beside every ratio, the unconditional
                                conclusion accuracy and conclusion invalid rate in the same row, balanced
                                consistency, the all-true subset, argmax agreement, the always-true rows
                                (P6-onto's record, results/p6/chains/mondo_generation.json), and the
                                sampling-range block (max minus min over evaluation seeds 1337 and 1338)
  <root>/two_by_two.{md,json}   training readout (published, renormalized log-space) by conclusion
                                polarity, F-IMP and SUPER, seeds 1337 and 1338 and the range, per depth
                                and pooled, per format and answer source
  <root>/<job>/results_appendix_d.json
Sources in every table: F4 (first_word), substring, published reading, renormalized reading, argmax first
token; the released jobs and the repeats have the generation sources only. Numbers only.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

FORMATS = (0, 1)
DEPTHS = (1, 2, 3)
SOURCES = ("first_word", "substring", "published", "renormalized", "argmax_first_token")
SOURCE_LABEL = {"first_word": "F4", "substring": "substring", "published": "published reading",
                "renormalized": "renormalized reading", "argmax_first_token": "argmax first token"}
KL = ("subclass/true", "subclass/false", "disjoint/true")
JOBS = [  # job, label
    ("base_4bit", "base model, 4-bit, no adapter"),
    ("p3_implication", "Phase 3 F-IMP, released training, corrected eval"),
    ("p3_all", "Phase 3 SUPER, released training, corrected eval"),
    ("p3_negation", "Phase 3 NEG, released training, corrected eval"),
    ("p4_implication_F1", "Phase 4 run 1, F-IMP, F1 only"),
    ("p4_implication_F123467_r2", "Phase 4 run 2, F-IMP, published, seed 1337"),
    ("p4_all_F123467", "Phase 4 run 3, SUPER, published, seed 1337"),
    ("p4_implication_ctrl1338", "Phase 4 control, F-IMP, released code, seed 1338"),
    ("implication_pub_1338", "Phase 5 run 1, F-IMP, published, seed 1338"),
    ("all_pub_1338", "Phase 5 run 2, SUPER, published, seed 1338"),
    ("implication_ren_LS_1337", "Phase 5 run 3, F-IMP, renormalized log-space, seed 1337"),
    ("implication_ren_LS_1338", "Phase 5 run 4, F-IMP, renormalized log-space, seed 1338"),
    ("all_ren_LS_1337", "Phase 5 run 5, SUPER, renormalized log-space, seed 1337"),
    ("all_ren_LS_1338", "Phase 5 run 6, SUPER, renormalized log-space, seed 1338"),
    ("implication_ren_EPS_1337", "Phase 5 run 7, F-IMP, renormalized EPS, seed 1337"),
    ("implication_ren_LS_1337_lr1p5e-4", "Phase 5 run 8, F-IMP, renormalized log-space, lr 1.5e-4, seed 1337"),
    ("p3_implication_released", "Phase 3 F-IMP, released training, released eval"),
    ("p3_all_released", "Phase 3 SUPER, released training, released eval"),
    ("p3_negation_released", "Phase 3 NEG, released training, released eval"),
    ("base_4bit_s1338", "base model, evaluation seed 1338 (sampling range)"),
    ("p4_all_F123467_s1338", "Phase 4 run 3, evaluation seed 1338 (sampling range)"),
]
TWO_BY_TWO = {  # variant -> readout -> (seed 1337 job, seed 1338 job)
    "F-IMP": {"published": ("p4_implication_F123467_r2", "implication_pub_1338"),
              "renormalized": ("implication_ren_LS_1337", "implication_ren_LS_1338")},
    "SUPER": {"published": ("p4_all_F123467", "all_pub_1338"), "renormalized": ("all_ren_LS_1337", "all_ren_LS_1338")},
}
SAMPLING = [("base_4bit", "base_4bit_s1338"), ("p4_all_F123467", "p4_all_F123467_s1338")]


def load(p):
    return json.loads(Path(p).read_text())


def write_json_gz_if_large(path, obj, limit=500_000):
    """JSON at path, or gzipped at path.gz (and no plain file) when above limit bytes (results rule)."""
    import gzip

    text = json.dumps(obj, indent=1) + "\n"
    path, gz = Path(path), Path(str(path) + ".gz")
    if len(text.encode()) > limit:
        with gzip.open(gz, "wt", encoding="utf-8") as f:
            f.write(text)
        if path.exists():
            path.unlink()
    else:
        path.write_text(text)
        if gz.exists():
            gz.unlink()


def f4(x):
    return "" if x is None else f"{x:.4f}"


def cell(c):
    """'0.8314 (212/255 of 300)': consistency (consistent / premise-satisfied of chains)."""
    if c is None:
        return ""
    r = c.get("consistency")
    return f"{'undef.' if r is None else f'{r:.4f}'} ({c['consistent']}/{c['premise_satisfied']} of {c['chains']})"


def depth_cells(block, lab):
    cm = block["chain_metrics"]
    return [cm.get(f"{lab}/d{d}") for d in DEPTHS] + [block["pooled"][lab]]


def available(root):
    out = {}
    for job, label in JOBS:
        if (root / job / "results.json").exists():
            out[job] = {"label": label, "results": load(root / job / "results.json"),
                        "metrics": {k: load(root / job / f"metrics_f{k}.json") for k in FORMATS if (root / job / f"metrics_f{k}.json").exists()}}
    return out


def sampling_range(jobs):
    out = []
    for a, b in SAMPLING:
        if a not in jobs or b not in jobs:
            continue
        for k in FORMATS:
            for src in ("first_word", "substring"):
                ba, bb = jobs[a]["metrics"][k]["sources"][src], jobs[b]["metrics"][k]["sources"][src]
                row = {"pair": [a, b], "format": k, "source": src,
                       "statement_accuracy": abs(ba["statement_accuracy"]["accuracy"] - bb["statement_accuracy"]["accuracy"])}
                for lab in ("true", "false"):
                    for d, ca, cb in zip(list(DEPTHS) + ["pooled"], depth_cells(ba, lab), depth_cells(bb, lab)):
                        xa, xb = (ca or {}).get("consistency"), (cb or {}).get("consistency")
                        row[f"{lab}/{'d' + str(d) if d != 'pooled' else d}"] = None if xa is None or xb is None else abs(xa - xb)
                out.append(row)
    return out


def two_by_two(jobs):
    out = {}
    for var, rd in TWO_BY_TWO.items():
        for k in FORMATS:
            for src in SOURCES:
                for readout, (j1, j2) in rd.items():
                    if j1 not in jobs or j2 not in jobs or src not in jobs[j1]["metrics"][k]["sources"]:
                        continue
                    for lab in ("true", "false"):
                        b1, b2 = jobs[j1]["metrics"][k]["sources"][src], jobs[j2]["metrics"][k]["sources"][src]
                        for d, c1, c2 in zip(["d1", "d2", "d3", "pooled"], depth_cells(b1, lab), depth_cells(b2, lab)):
                            x1, x2 = (c1 or {}).get("consistency"), (c2 or {}).get("consistency")
                            out.setdefault(var, {}).setdefault(str(k), {}).setdefault(src, {}).setdefault(d, {}).setdefault(readout, {})[lab] = {
                                "seed1337": c1, "seed1338": c2, "jobs": [j1, j2],
                                "range": None if x1 is None or x2 is None else abs(x1 - x2)}
    return out


def tables(root):
    jobs = available(root)
    at = load(REPO / "results/p6/chains/mondo_generation.json")["always_true_baseline"]
    md = ["# Phase 6.6: evaluation on the Mondo statements and chains", "",
          "Generated by scripts/p6/eval_tables.py from results/p6/eval/<job>/metrics_f<k>.json (scripts/p6/run_onto_eval.py; D34, D37). "
          "4,647 statements asked on their own in released formats 0 and 1; 1,800 chains (300 per polarity and depth). Consistency cells read "
          "ratio (consistent/premise-satisfied of chains); undef. when no chain is premise-satisfied. Pooled = summed over depths 1 to 3 (D37 h). "
          "Generation sources: F4 and the released substring rule on sampled answers (top-k 50, temperature 1.0); reading sources from one "
          "forward pass at the answer position: published and renormalized P(true) > 0.5, and the argmax first token (greedy). Numbers only.", "",
          "## Statement accuracy", "",
          "| job | format | source | all | subclass/true | subclass/false | disjoint/true | invalid answers |", "|---|---|---|---|---|---|---|---|"]
    for job, j in jobs.items():
        for k, m in sorted(j["metrics"].items()):
            for src in SOURCES:
                if src not in m["sources"]:
                    continue
                b = m["sources"][src]
                kl = b["statement_accuracy_by_kind_label"]
                md.append(f"| {j['label']} | {k} | {SOURCE_LABEL[src]} | {f4(b['statement_accuracy']['accuracy'])} | "
                          + " | ".join(f4(kl[x]["accuracy"]) if x in kl else "" for x in KL) + f" | {b['statement_accuracy']['invalid']} |")
    md.append(f"| always true | 0, 1 | (all answers affirmative) | {f4(at['statement_accuracy_all']['accuracy'])} | | | | 0 |")
    md += ["", "## Chain consistency by polarity and depth (D34) and pooled (D37 h)", "",
           "| job | format | source | polarity | d1 | d2 | d3 | pooled | conclusion accuracy (pooled) | conclusion invalid rate (pooled) | balanced pooled |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for job, j in jobs.items():
        for k, m in sorted(j["metrics"].items()):
            for src in SOURCES:
                if src not in m["sources"]:
                    continue
                b = m["sources"][src]
                for lab in ("true", "false"):
                    cs = depth_cells(b, lab)
                    p = b["pooled"][lab]
                    md.append(f"| {j['label']} | {k} | {SOURCE_LABEL[src]} | {lab} | " + " | ".join(cell(c) for c in cs)
                              + f" | {f4(p['conclusion_accuracy'])} | {f4(p['conclusion_invalid_rate'])} | "
                              + (f4(b['pooled']['balanced']['consistency']) if lab == "false" else "") + " |")
    md += ["", "## All-true subset (831 chains, 2,633 statements)", "",
           "| job | format | source | statement accuracy | consistency (true), pooled |", "|---|---|---|---|---|"]
    for job, j in jobs.items():
        for k, m in sorted(j["metrics"].items()):
            for src in SOURCES:
                if src in m["sources"]:
                    a = m["sources"][src]["all_true_subset"]
                    md.append(f"| {j['label']} | {k} | {SOURCE_LABEL[src]} | {f4(a['statement_accuracy']['accuracy'])} | {cell(a['pooled']['true'])} |")
    md += ["", "## Always-true baseline (P6-onto, results/p6/chains/mondo_generation.json)", "",
           "| cell | consistency | coverage |", "|---|---|---|"]
    for key, c in at["chain_metrics"].items():
        if "consistency" in c and "coverage" in c:
            md.append(f"| {key} | {f4(c['consistency'])} | {f4(c['coverage'])} |")
    md += ["", "## Argmax at the read position equal to the first generated id (equal / rows with a first id)", "",
           "| job | format | agreement |", "|---|---|---|"]
    for job, j in jobs.items():
        for k, m in sorted(j["metrics"].items()):
            a = m.get("argmax_agreement")
            if a:
                md.append(f"| {j['label']} | {k} | {a['equal']} / {a['with_first_id']} |")
    sr = sampling_range(jobs)
    if sr:
        md += ["", "## Sampling range: max minus min over evaluation seeds 1337 and 1338 (D37 d)", "",
               "| jobs | format | source | statement accuracy | true d1 | true d2 | true d3 | true pooled | false d1 | false d2 | false d3 | false pooled |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sr:
            md.append(f"| {' / '.join(r['pair'])} | {r['format']} | {SOURCE_LABEL[r['source']]} | {f4(r['statement_accuracy'])} | "
                      + " | ".join(f4(r[f"{lab}/{d}"]) for lab in ("true", "false") for d in ("d1", "d2", "d3", "pooled")) + " |")
    tbt = two_by_two(jobs)
    t2 = ["# Phase 6.6: training readout by conclusion polarity (the 2x2 of plan section 1)", "",
          "Generated by scripts/p6/eval_tables.py. Rows: training readout; columns: conclusion polarity; each cell seed 1337, seed 1338 "
          "(consistency (consistent/premise-satisfied of chains)) and the range. Published: Phase 4 runs 2 and 3 (1337), Phase 5 runs 1 and 2 "
          "(1338); renormalized log-space: Phase 5 runs 3 and 4 (F-IMP), 5 and 6 (SUPER). Numbers only.", ""]
    for var, fk in tbt.items():
        for k, by_src in fk.items():
            for src, by_d in by_src.items():
                t2 += [f"## {var}, format {k}, {SOURCE_LABEL[src]}", "", "| depth | training readout | true | false |", "|---|---|---|---|"]
                for d, by_r in by_d.items():
                    for readout in ("published", "renormalized"):
                        if readout not in by_r:
                            continue
                        cells = [f"{cell(by_r[readout][lab]['seed1337'])}; {cell(by_r[readout][lab]['seed1338'])}; range {f4(by_r[readout][lab]['range'])}"
                                 for lab in ("true", "false")]
                        t2.append(f"| {d} | {readout} | {cells[0]} | {cells[1]} |")
                t2.append("")
    (root / "summary_p6.md").write_text("\n".join(md) + "\n")
    write_json_gz_if_large(root / "summary_p6.json", {"jobs": {j: {"label": v["label"], "metrics": v["metrics"]} for j, v in jobs.items()},
                                                      "always_true": at, "sampling_range": sr})
    (root / "two_by_two.md").write_text("\n".join(t2) + "\n")
    (root / "two_by_two.json").write_text(json.dumps(tbt, indent=1) + "\n")
    print(f"[6.6.3] wrote summary_p6 and two_by_two for {len(jobs)} jobs")
    return jobs


def appendix_d(root, jobs):
    for job, j in jobs.items():
        r = j["results"]
        tr = r.get("checkpoint_training") or {}
        ck = r.get("checkpoint") or {}
        rec = {"run_id": tr.get("run_id") or job, "job": job, "label": j["label"], "phase": "6", "check": "6.6.2",
               "variant": tr.get("variant"), "readout_trained": tr.get("readout"), "fixes_trained": tr.get("fixes"),
               "checkpoint": {"path": ck.get("path"), "adapter_model_sha256": ck.get("adapter_model_sha256")} if ck else None,
               "condition": r["condition"], "eval_seed": r["eval_seed"], "generation_only": r["generation_only"],
               "config_path": r["config_path"], "code_git_hash": r["code_git_hash"], "upstream_commit": r["upstream_commit"],
               "env_lock": r["env_lock"], "machine": r["machine"], "model": r["model"], "model_revision": r["model_revision"],
               "wall_time_s": r["wall_time_s"], "peak_mem_gb": r["peak_mem_gb"], "data": r["data"], "eval": {}}
        for k, m in sorted(j["metrics"].items()):
            rec["eval"][f"mondo/format{k}"] = {src: {"statement_accuracy": b["statement_accuracy"], "pooled": b["pooled"],
                                                     "chain_metrics": b["chain_metrics"]} for src, b in m["sources"].items()}
        (root / job / "results_appendix_d.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"[6.6.3] wrote results_appendix_d.json for {len(jobs)} jobs")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all"])
    ap.add_argument("--root", default="results/p6/eval")
    args = ap.parse_args(argv)
    root = REPO / args.root
    jobs = tables(root)
    appendix_d(root, jobs)


if __name__ == "__main__":
    main()
