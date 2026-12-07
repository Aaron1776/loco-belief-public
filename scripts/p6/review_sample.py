"""6.3: the 50-fact readability review sample and the 20-item false-label pilot for one ontology file.

  docker exec -u 1000:1000 -w /workspace -e LOCO_CODE_GIT_HASH=<hash> loco-p6onto \
      python scripts/p6/review_sample.py --ontology doid-merged|mondo [--plan review|rereview] [--seed N]

--plan review (default, seed 1337): the first 6.3 review, selection v1 and templates V1 (reproduces it).
--plan rereview (seed 1338): fresh items for the revised templates (REREVIEW_PLAN), selection v2 and
templates V2, excluding every (kind, x, y) of the first review; no pilot. Writes
data/derived/ontology/rereview_<key>.tsv and results/p6/review/<key>_rereview.json.
--derived-dir and --results-dir redirect the outputs (used to check that a rerun reproduces them).

Inputs: the 6.2 survey outputs (data/work/p6/<key>/*.tsv, each checked against the sha256 in
results/p6/survey/<key>/survey.json) and the ontology file (sha256 checked against the pins).
Outputs (deterministic for a seed):
  data/derived/ontology/review_50_<key>.tsv   the 50 facts (REVIEW_PLAN in src/ontology/templates.py)
  data/derived/ontology/pilot_20_<key>.tsv    20 entailed-false conclusions with premises and axiom,
                                              each probe checked by ELK (and HermiT on DOID)
  results/p6/review/<key>_sample.json         seed, code hash, input trace, ROBOT calls, probe results
Verdicts are written by hand in data/derived/ontology/{review_50,pilot_20}_<key>_verdicts.tsv.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.ontology import facts, robot, sources, templates  # noqa: E402

PROBE_NS = "http://example.org/p6probe/PRB_"


def write_tsv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in r.items()})


def probe_owl(pairs):
    lines = ['<?xml version="1.0"?>',
             '<rdf:RDF xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">',
             '    <owl:Ontology rdf:about="http://example.org/p6probe.owl"/>']
    for i, (x, y) in enumerate(pairs, 1):
        lines += [f'    <owl:Class rdf:about="{PROBE_NS}{i}"><owl:equivalentClass><owl:Class>',
                  '        <owl:intersectionOf rdf:parseType="Collection">',
                  f'            <rdf:Description rdf:about="{x}"/><rdf:Description rdf:about="{y}"/>',
                  '        </owl:intersectionOf></owl:Class></owl:equivalentClass></owl:Class>']
    lines.append("</rdf:RDF>")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", required=True, choices=["doid-merged", "mondo"])
    ap.add_argument("--plan", choices=["review", "rereview"], default="review")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--derived-dir", type=Path, default=REPO / "data" / "derived" / "ontology")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results" / "p6" / "review")
    args = ap.parse_args(argv)
    if args.seed is None:
        args.seed = 1337 if args.plan == "review" else 1338
    if args.plan == "rereview":
        return rereview(args)
    key = args.ontology
    src = sources.ONTOLOGIES[key]
    owl = src.path(REPO)
    digest = hashlib.sha256(owl.read_bytes()).hexdigest()
    if digest != src.sha256:
        raise SystemExit(f"input check failed: {owl} {digest}")

    data = facts.OntologyData(REPO, key, selection="v1")
    review = facts.sample_review(data, templates.REVIEW_PLAN[key], args.seed)
    pilot = facts.sample_false_pilot(data, args.pilot_n, args.seed)

    work = REPO / "data" / "work" / "p6" / key
    probes = work / "pilot_probes.owl"
    probes.write_text(probe_owl([(p["x"], p["y"]) for p in pilot]))
    out_dir = args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"{key}_robot_log.txt"
    log.write_text("")
    calls, verdicts = [], {}
    reasoners = ["ELK", "HermiT"] if key == "doid-merged" else ["ELK"]
    for reasoner in reasoners:
        listing = work / f"pilot_unsat_{reasoner}.txt"
        if listing.exists():
            listing.unlink()
        rec = robot.run(["merge", "--input", str(owl), "--input", str(probes), "explain", "--reasoner", reasoner,
                         "--mode", "unsatisfiability", "--unsatisfiable", "list", "--explanation", str(listing)],
                        log_path=log, check=False)
        calls.append({k: v for k, v in rec.items() if k not in ("stdout", "stderr", "stderr_tail")})
        listed = set(listing.read_text().split()) if listing.exists() and rec["exit"] == 0 else None
        for i, p in enumerate(pilot, 1):
            p[f"probe_{reasoner}"] = "n/a" if listed is None else ("unsatisfiable" if f"{PROBE_NS}{i}" in listed else "satisfiable")
        verdicts[reasoner] = None if listed is None else {"listed": len(listed),
                                                          "probes_unsatisfiable": sum(f"{PROBE_NS}{i}" in listed for i in range(1, len(pilot) + 1)),
                                                          "other_unsatisfiable": sorted(c for c in listed if not c.startswith(PROBE_NS))}

    derived = args.derived_dir
    write_tsv(derived / f"review_50_{key}.tsv", review,
              ["item", "kind", "text", "x", "x_label", "y", "y_label", "axiom", "axiom_kind"])
    write_tsv(derived / f"pilot_20_{key}.tsv", pilot,
              ["item", "text", "label", "x", "x_label", "y", "y_label", "axiom", "axiom_kind", "operand_x", "operand_x_label",
               "operand_y", "operand_y_label", "depth_x", "depth_y", "premises"] + [f"probe_{r}" for r in reasoners])
    rec = {"task": "6.3", "ontology": key, "input_sha256": digest, "seed": args.seed,
           "code_git_hash": os.environ.get("LOCO_CODE_GIT_HASH", ""), "survey_code_hash": data.survey_code_hash,
           "trace_sha256": data.trace, "review_plan": templates.REVIEW_PLAN[key], "templates": templates.TEMPLATES,
           "candidates": {"subclass": len(data.subclass_candidates()),
                          "disjoint_axioms_with_two_own_operands": len(data.disjoint_axioms_own()),
                          **{k: len(data.relation_candidates(k)) for k, _ in templates.REVIEW_PLAN[key] if k in templates.PROPERTIES}},
           "pilot_axioms_used": len({p["axiom"] for p in pilot}), "pilot_max_items_per_axiom": max(
               sum(1 for q in pilot if q["axiom"] == p["axiom"]) for p in pilot),
           "probe_results": verdicts, "robot_calls": calls}
    (out_dir / f"{key}_sample.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"ontology": key, "review": len(review), "pilot": len(pilot), "probe_results": verdicts,
                      "calls": [(c["exit"], c["wall_s"], c["peak_rss_gb"]) for c in calls]}))


def rereview(args):
    key = args.ontology
    src = sources.ONTOLOGIES[key]
    digest = hashlib.sha256(src.path(REPO).read_bytes()).hexdigest()
    if digest != src.sha256:
        raise SystemExit(f"input check failed: {src.path(REPO)} {digest}")
    data = facts.OntologyData(REPO, key, selection="v2")
    with open(args.derived_dir / f"review_50_{key}.tsv", newline="") as fh:
        first = [(r["kind"], r["x"], r["y"]) for r in csv.DictReader(fh, delimiter="\t")]
    plan = templates.REREVIEW_PLAN[key]
    items = facts.sample_review(data, plan, args.seed, exclude=first)
    write_tsv(args.derived_dir / f"rereview_{key}.tsv", items,
              ["item", "kind", "text", "x", "x_label", "y", "y_label", "axiom", "axiom_kind", "filler_in_subject",
               "article_skipped"])
    loc = data.relation_candidates("has_location")
    rec = {"task": "6.3 re-review", "ontology": key, "input_sha256": digest, "seed": args.seed,
           "code_git_hash": os.environ.get("LOCO_CODE_GIT_HASH", ""), "survey_code_hash": data.survey_code_hash,
           "trace_sha256": data.trace, "plan": plan, "templates": templates.TEMPLATES,
           "no_article_templates": templates.NO_ARTICLE, "domain_root": data.domain_root,
           "selection_counts": data.selection_counts, "excluded_first_review_items": len(first),
           "candidates": {"subclass": len(data.subclass_candidates()),
                          "disjoint_axioms_with_two_eligible_operands": len(data.disjoint_axioms_own()),
                          "has_location": len(loc),
                          "has_location_filler_in_subject": sum(f["filler_in_subject"] for f in loc),
                          "has_location_article_skipped": sum(f["article_skipped"] for f in loc)}}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / f"{key}_rereview.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"ontology": key, "items": len(items), "selection_counts": data.selection_counts,
                      "candidates": rec["candidates"]}))


if __name__ == "__main__":
    main()
