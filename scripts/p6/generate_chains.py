"""6.4: generate the polarity-balanced chain set for one ontology file (approach approved 2026-11-17 UTC).

  docker exec -u 1000:1000 -w /workspace -e LOCO_CODE_GIT_HASH=<hash> loco-p6onto \\
      python scripts/p6/generate_chains.py --ontology mondo|doid-merged [--dry-run]

Sampling (src/ontology/chains.py, seed 1337, 300 chains per depth per polarity, depths 1 to 3) is the
same with and without --dry-run.
  --dry-run   sampling only: chain and statement counts, exact feasibility under the per-axiom cap,
              all-true subset size, always-true baseline (D34) -> results/p6/chains/<key>_dryrun.json.
              Nothing else is written and no reasoner runs.
  full run    stops if any (depth, polarity) cell is below the target (decision: report the feasible
              number and stop). Otherwise verifies every label with probe classes through
              `robot explain --mode unsatisfiability --unsatisfiable list` (ELK; HermiT on DOID; on Mondo a
              HermiT sample with a time limit), and writes:
                data/derived/ontology/chains_<key>.jsonl.gz       one chain record per line
                data/derived/ontology/statements_<key>.tsv(.gz)   statements unique by text
                data/derived/ontology/all_true_<key>.tsv          the all-true subset (statement ids)
                results/p6/chains/<key>_generation.json           counts, checks, reasoner calls
Probe kinds (each expected unsatisfiable unless a control):
  S  true subclass statement x kind of y:  P SubClassOf x, P DisjointWith y   (unsat iff x SubClassOf y)
  F  false conclusion x kind of y:         P EquivalentTo (x and y)           (unsat iff x, y disjoint)
  D  disjointness premise A, B:             P EquivalentTo (A and B)
  C  control, 20 false conclusions as S:   expected satisfiable (x is not a subclass of y)
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.ontology import chains as ch, facts, metrics, robot, sources  # noqa: E402

PROBE = "http://example.org/p6chain/"
DEPTHS = (1, 2, 3)
ALL_TRUE_TARGET = 2635
GZ_LIMIT = 4 * 1024 * 1024


def probe_owl(probes):
    lines = ['<?xml version="1.0"?>',
             '<rdf:RDF xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
             'xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">',
             '    <owl:Ontology rdf:about="http://example.org/p6chain.owl"/>']
    for pid, kind, x, y in probes:
        if kind in ("S", "C"):
            lines.append(f'    <owl:Class rdf:about="{PROBE}{pid}"><rdfs:subClassOf rdf:resource="{x}"/>'
                         f'<owl:disjointWith rdf:resource="{y}"/></owl:Class>')
        else:
            lines.append(f'    <owl:Class rdf:about="{PROBE}{pid}"><owl:equivalentClass><owl:Class><owl:intersectionOf '
                         f'rdf:parseType="Collection"><rdf:Description rdf:about="{x}"/><rdf:Description rdf:about="{y}"/>'
                         '</owl:intersectionOf></owl:Class></owl:equivalentClass></owl:Class>')
    lines.append("</rdf:RDF>")
    return "\n".join(lines) + "\n"


def sample(key, n, seed):
    data = facts.OntologyData(REPO, key, selection="v2")
    cb = ch.ChainBuilder(data)
    rng = random.Random(seed)
    used, all_chains, cells = set(), [], {}
    for d in DEPTHS:
        t0 = time.monotonic()
        tc = cb.sample_true(d, n, rng, used)
        fc, fstats = cb.sample_false(d, n, rng, used)
        cells[d] = {"true": len(tc), "false": len(fc), "false_stats": fstats, "wall_s": round(time.monotonic() - t0, 1)}
        all_chains += tc + fc
    chains, statements = ch.assemble(all_chains, key)
    subset_chains, subset_ids = ch.all_true_subset(chains, statements, ALL_TRUE_TARGET, random.Random(seed + 1))
    return data, chains, statements, cells, subset_chains, subset_ids


def summary(data, chains, statements, cells, subset_chains, subset_ids, n):
    by_id = {s["statement_id"]: s for s in statements}
    subset_set = set(subset_chains)
    base = metrics.chain_metrics(chains, metrics.always_true(statements))
    sub = [c for c in chains if c["chain_id"] in subset_set]
    sub_statements = [by_id[i] for i in subset_ids]
    return {
        "target_per_cell": n, "depths": list(DEPTHS),
        "selection_counts": data.selection_counts,
        "cells": cells,
        "feasible": all(c["true"] >= n and c["false"] >= n for c in cells.values()),
        "chains": len(chains),
        "chains_by_cell": dict(Counter(f"{c['label']}/d{c['depth']}" for c in chains)),
        "statements": len(statements),
        "statements_by_kind_label": dict(Counter(f"{s['kind']}/{s['label']}" for s in statements)),
        "premises_per_chain": dict(Counter(f"{c['label']}/d{c['depth']}:{len(c['premises'])}" for c in chains)),
        "false_split_pq": dict(Counter(f"d{c['depth']}:p{c['p']}q{c['q']}" for c in chains if c["label"] == "false")),
        "label_overlap_by_cell": dict(Counter(f"{c['label']}/d{c['depth']}" for c in chains if c["label_overlap"])),
        "false_axioms_used": len({c["axiom"]["id"] for c in chains if c["label"] == "false"}),
        "false_max_share_by_depth": {d: max(Counter(c["axiom"]["id"] for c in chains if c["label"] == "false" and c["depth"] == d).values(), default=0)
                                     for d in DEPTHS},
        "all_true_subset": {"chains": len(subset_chains), "statements": len(subset_ids),
                            "chains_by_depth": dict(Counter(c["depth"] for c in sub))},
        "always_true_baseline": {"chain_metrics": base,
                                 "statement_accuracy_all": metrics.statement_accuracy(statements, metrics.always_true(statements)),
                                 "all_true_subset_chain_metrics": metrics.chain_metrics(sub, metrics.always_true(statements)),
                                 "all_true_subset_statement_accuracy": metrics.statement_accuracy(sub_statements, metrics.always_true(statements))},
    }


def write_tsv_maybe_gz(path, rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in r.items()})
    raw = buf.getvalue().encode()
    if len(raw) > GZ_LIMIT:
        path = path.with_suffix(path.suffix + ".gz")
        with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
            gz.write(raw)
    else:
        path.write_bytes(raw)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ontology", required=True, choices=["mondo", "doid-merged"])
    ap.add_argument("--n", type=int, default=300, help="chains per depth per polarity")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--hermit-sample", type=int, default=100, help="Mondo: probes checked by HermiT")
    ap.add_argument("--hermit-timeout", type=int, default=1800)
    args = ap.parse_args(argv)
    key = args.ontology
    src = sources.ONTOLOGIES[key]
    owl = src.path(REPO)
    digest = hashlib.sha256(owl.read_bytes()).hexdigest()
    if digest != src.sha256:
        raise SystemExit(f"input check failed: {owl} {digest}")
    t0 = time.monotonic()
    data, chains, statements, cells, subset_chains, subset_ids = sample(key, args.n, args.seed)
    rec = {"task": "6.4", "ontology": key, "input_sha256": digest, "seed": args.seed,
           "code_git_hash": os.environ.get("LOCO_CODE_GIT_HASH", ""), "survey_code_hash": data.survey_code_hash,
           "trace_sha256": data.trace, "dry_run": args.dry_run,
           **summary(data, chains, statements, cells, subset_chains, subset_ids, args.n),
           "sampling_wall_s": round(time.monotonic() - t0, 1)}
    out_dir = REPO / "results" / "p6" / "chains"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        (out_dir / f"{key}_dryrun.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({k: rec[k] for k in ("ontology", "feasible", "chains", "statements", "chains_by_cell", "all_true_subset")}, default=str))
        return
    if not rec["feasible"]:
        (out_dir / f"{key}_generation.json").write_text(json.dumps({**rec, "status": "stopped: infeasible"}, indent=1, sort_keys=True, default=str) + "\n")
        raise SystemExit("infeasible cell; nothing generated (see the dry-run counts)")

    # Probes.
    probes, pmap = [], {}
    for s in statements:
        kind = "D" if s["kind"] == "disjoint" else ("S" if s["label"] == "true" else "F")
        pid = f"{kind}{len(probes) + 1:05d}"
        probes.append((pid, kind, s["x"], s["y"]))
        pmap[pid] = s["statement_id"]
    false_concl = [s for s in statements if s["label"] == "false"]
    for s in random.Random(args.seed + 2).sample(false_concl, min(20, len(false_concl))):
        pid = f"C{len(probes) + 1:05d}"
        probes.append((pid, "C", s["x"], s["y"]))
        pmap[pid] = s["statement_id"]
    work = REPO / "data" / "work" / "p6" / key
    log = out_dir / f"{key}_robot_log.txt"
    log.write_text("")
    calls, verdict = [], {}
    plan = [("ELK", probes, None)]
    if key == "doid-merged":
        plan.append(("HermiT", probes, None))
    else:
        hs = random.Random(args.seed + 3).sample([p for p in probes if p[1] != "C"], min(args.hermit_sample, len(probes)))
        hs += [p for p in probes if p[1] == "C"][:5]
        plan.append(("HermiT", hs, args.hermit_timeout))
    for reasoner, plist, timeout in plan:
        pfile = work / f"chain_probes_{reasoner}.owl"
        pfile.write_text(probe_owl(plist))
        listing = work / f"chain_unsat_{reasoner}.txt"
        if listing.exists():
            listing.unlink()
        r = robot.run(["merge", "--input", str(owl), "--input", str(pfile), "explain", "--reasoner", reasoner, "--mode",
                       "unsatisfiability", "--unsatisfiable", "list", "--explanation", str(listing)],
                      log_path=log, check=False, timeout=timeout)
        calls.append({k: v for k, v in r.items() if k not in ("stdout", "stderr", "stderr_tail")})
        listed = set(listing.read_text().split()) if (r["exit"] == 0 and listing.exists()) else None
        res = {}
        for pid, kind, _, _ in plist:
            if listed is None:
                res[pid] = "not run"
            else:
                unsat = PROBE + pid in listed
                res[pid] = "pass" if unsat == (kind != "C") else "FAIL"
        verdict[reasoner] = {"probes": len(plist), "exit": r["exit"], "timed_out": r.get("timed_out", False),
                             "counts": dict(Counter(f"{pid[0]}:{v}" for pid, v in res.items())),
                             "other_unsatisfiable": sorted(c for c in (listed or ()) if not c.startswith(PROBE))[:20],
                             "results": res}
    by_sid = {s["statement_id"]: s for s in statements}
    for reasoner, v in verdict.items():
        for pid, res in v["results"].items():
            if pid[0] != "C":
                by_sid[pmap[pid]][f"check_{reasoner}"] = res
    elk_ok = all(v == "pass" for v in verdict["ELK"]["results"].values())
    hermit_ok = all(v in ("pass", "not run") for v in verdict["HermiT"]["results"].values())
    for c in chains:
        c["reasoner"] = {r: {"conclusion": by_sid[c["conclusion"]["statement_id"]].get(f"check_{r}", "not run"),
                             "premises": sorted({by_sid[s["statement_id"]].get(f"check_{r}", "not run") for s in c["premises"]})}
                         for r in verdict}
        c["nodes"] = [{"iri": n, "label": data.label(n)} for n in c["nodes"]]
        c["ontology"] = key
    derived = REPO / "data" / "derived" / "ontology"
    cpath = derived / f"chains_{key}.jsonl.gz"
    with open(cpath, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        for c in chains:
            gz.write((json.dumps(c, sort_keys=True) + "\n").encode())
    subset_set = set(subset_ids)
    for s in statements:
        s["in_all_true_subset"] = s["statement_id"] in subset_set
    spath = write_tsv_maybe_gz(derived / f"statements_{key}.tsv", statements,
                               ["statement_id", "text", "kind", "label", "x", "x_label", "y", "y_label", "premise_of",
                                "conclusion_of", "in_all_true_subset"] + [f"check_{r}" for r in verdict])
    apath = write_tsv_maybe_gz(derived / f"all_true_{key}.tsv",
                               [{"statement_id": i, "label": "true", "text": by_sid[i]["text"]} for i in subset_ids],
                               ["statement_id", "label", "text"])
    rec.update({"status": "complete" if elk_ok and hermit_ok else "complete with failed checks",
                "reasoner": {r: {k: v for k, v in x.items() if k != "results"} for r, x in verdict.items()},
                "all_labels_pass_elk": elk_ok, "no_hermit_failure": hermit_ok, "robot_calls": calls,
                "outputs": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (cpath, spath, apath)},
                "wall_s": round(time.monotonic() - t0, 1)})
    (out_dir / f"{key}_generation.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: rec[k] for k in ("ontology", "status", "chains", "statements", "reasoner")}, default=str)[:3000])


if __name__ == "__main__":
    main()
