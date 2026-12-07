"""6.4 addition: HermiT on a BOT locality module of the Mondo HermiT sample (2026-11-18).

  docker exec -u 1000:1000 -w /workspace -e LOCO_CODE_GIT_HASH=<hash> loco-p6onto \\
      python scripts/p6/hermit_module_check.py

1. Rebuild the 105 HermiT sample probes of the 6.4 run (100 non-control probes, seed 1340, plus the
   first 5 controls) from the committed statement table, with the probe numbering and the control
   draw (seed 1339) of scripts/p6/generate_chains.py, and check the file is byte-identical to the
   probe file of that run (data/work/p6/mondo/chain_probes_HermiT.owl) when it is present.
2. `robot merge --input mondo.owl --input <probes> extract --method BOT --term-file <seeds> --output <module>`
   with the probe classes and every class they mention as seeds.
3. Module size (robot measure), then `explain --mode unsatisfiability --unsatisfiable list` on the
   module with ELK (must give the 105 results of ELK on the full file) and with HermiT (24 GB heap,
   30 min limit).
Outputs: data/derived/ontology/hermit_module_checks_mondo.tsv (one row per sample probe; the 6.4
statement table and chain records are not changed), results/p6/chains/mondo_hermit_module.json and
mondo_hermit_module_robot_log.txt. Intermediates in data/work/p6/mondo/ (gitignored).
"""
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.ontology import robot, sources  # noqa: E402

_spec = importlib.util.spec_from_file_location("p6_generate_chains", REPO / "scripts" / "p6" / "generate_chains.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

SEED = 1337
NOTE = "on the BOT module of the sample"


def sample_probes(statements, seed=SEED, hermit_n=100):
    """The probe list and HermiT sample exactly as generate_chains.main builds them."""
    probes, pmap = [], {}
    for s in statements:
        kind = "D" if s["kind"] == "disjoint" else ("S" if s["label"] == "true" else "F")
        pid = f"{kind}{len(probes) + 1:05d}"
        probes.append((pid, kind, s["x"], s["y"]))
        pmap[pid] = s["statement_id"]
    false_concl = [s for s in statements if s["label"] == "false"]
    for s in random.Random(seed + 2).sample(false_concl, min(20, len(false_concl))):
        pid = f"C{len(probes) + 1:05d}"
        probes.append((pid, "C", s["x"], s["y"]))
        pmap[pid] = s["statement_id"]
    hs = random.Random(seed + 3).sample([p for p in probes if p[1] != "C"], min(hermit_n, len(probes)))
    hs += [p for p in probes if p[1] == "C"][:5]
    return hs, pmap


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def listed(path, rec):
    return set(Path(path).read_text().split()) if rec["exit"] == 0 and Path(path).exists() else None


def main():
    key = "mondo"
    src = sources.ONTOLOGIES[key]
    owl = src.path(REPO)
    if sha(owl) != src.sha256:
        raise SystemExit("input check failed")
    with open(REPO / "data" / "derived" / "ontology" / "statements_mondo.tsv", newline="") as fh:
        statements = list(csv.DictReader(fh, delimiter="\t"))
    by_sid = {s["statement_id"]: s for s in statements}
    hs, pmap = sample_probes(statements)
    work = REPO / "data" / "work" / "p6" / key / "hermit_module"
    work.mkdir(parents=True, exist_ok=True)
    probes = work / "sample_probes.owl"
    probes.write_text(gen.probe_owl(hs))
    original = REPO / "data" / "work" / "p6" / key / "chain_probes_HermiT.owl"
    reproduced = (original.exists() and original.read_bytes() == probes.read_bytes()) if original.exists() else None
    seeds = sorted({gen.PROBE + p[0] for p in hs} | {p[2] for p in hs} | {p[3] for p in hs})
    seed_file = work / "seeds.txt"
    seed_file.write_text("\n".join(seeds) + "\n")
    out = REPO / "results" / "p6" / "chains"
    log = out / "mondo_hermit_module_robot_log.txt"
    log.write_text("")
    calls = []

    def call(args, timeout=None):
        r = robot.run(args, log_path=log, check=False, timeout=timeout)
        calls.append({k: v for k, v in r.items() if k not in ("stdout", "stderr", "stderr_tail")})
        return r

    t0 = time.monotonic()
    module = work / "module_bot.owl"
    r_ext = call(["merge", "--input", str(owl), "--input", str(probes), "extract", "--method", "BOT",
                  "--term-file", str(seed_file), "--output", str(module)])
    size = {}
    if r_ext["exit"] == 0:
        m = work / "module_measure.json"
        if call(["measure", "--input", str(module), "--metrics", "essential", "--format", "json", "--output", str(m)])["exit"] == 0:
            met = json.loads(m.read_text())["metrics"]
            size = {k: met.get(k) for k in ("class_count", "axiom_count", "logical_axiom_count", "obj_property_count")}
    results = {}
    for reasoner, timeout in (("ELK", None), ("HermiT", 1800)):
        lst = work / f"unsat_{reasoner}.txt"
        if lst.exists():
            lst.unlink()
        if r_ext["exit"] != 0:
            results[reasoner] = {"exit": None, "listed": None}
            continue
        r = call(["explain", "--input", str(module), "--reasoner", reasoner, "--mode", "unsatisfiability",
                  "--unsatisfiable", "list", "--explanation", str(lst)], timeout=timeout)
        results[reasoner] = {"exit": r["exit"], "timed_out": r["timed_out"], "wall_s": r["wall_s"],
                             "peak_rss_gb": r["peak_rss_gb"], "listed": listed(lst, r)}
    full_elk = REPO / "data" / "work" / "p6" / key / "chain_unsat_ELK.txt"
    full_listed = set(full_elk.read_text().split()) if full_elk.exists() else None
    rows = []
    for pid, kind, x, y in hs:
        iri = gen.PROBE + pid
        expected = "satisfiable" if kind == "C" else "unsatisfiable"

        def res(lst):
            return "not run" if lst is None else ("unsatisfiable" if iri in lst else "satisfiable")
        elk_full = res(full_listed)
        elk_mod = res(results["ELK"]["listed"])
        her_mod = res(results["HermiT"]["listed"])
        s = by_sid[pmap[pid]]
        rows.append({"probe": pid, "kind": kind, "statement_id": s["statement_id"], "text": s["text"], "label": s["label"],
                     "expected": expected, "elk_full": elk_full, "elk_module": elk_mod, "hermit_module": her_mod,
                     "check_HermiT": "not run" if her_mod == "not run" else ("pass" if her_mod == expected else "FAIL"),
                     "note": NOTE})
    path = REPO / "data" / "derived" / "ontology" / "hermit_module_checks_mondo.tsv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rec = {"task": "6.4 addition (HermiT on a BOT module)", "code_git_hash": os.environ.get("LOCO_CODE_GIT_HASH", ""),
           "input_sha256": sha(owl), "statements_sha256": sha(REPO / "data" / "derived" / "ontology" / "statements_mondo.tsv"),
           "probes": len(hs), "probe_kinds": dict(Counter(p[1] for p in hs)), "seed_terms": len(seeds),
           "probe_file_sha256": sha(probes), "probe_file_equal_to_6_4_run": reproduced,
           "module_size": size, "module_sha256": sha(module) if module.exists() else None,
           "elk_full_vs_module_equal": None if full_listed is None or results["ELK"]["listed"] is None
           else all(r["elk_full"] == r["elk_module"] for r in rows),
           "elk_module_vs_expected": dict(Counter(r["elk_module"] == r["expected"] for r in rows)),
           "hermit_module": {k: v for k, v in results["HermiT"].items() if k != "listed"},
           "elk_module": {k: v for k, v in results["ELK"].items() if k != "listed"},
           "check_HermiT": dict(Counter(f"{r['kind']}:{r['check_HermiT']}" for r in rows)),
           "other_unsatisfiable_hermit": sorted(c for c in (results["HermiT"]["listed"] or ()) if not c.startswith(gen.PROBE)),
           "other_unsatisfiable_elk_module": sorted(c for c in (results["ELK"]["listed"] or ()) if not c.startswith(gen.PROBE)),
           "robot_calls": calls, "wall_s": round(time.monotonic() - t0, 1), "output_sha256": sha(path)}
    (out / "mondo_hermit_module.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: rec[k] for k in ("probe_file_equal_to_6_4_run", "module_size", "elk_full_vs_module_equal",
                                          "elk_module_vs_expected", "hermit_module", "check_HermiT", "wall_s")}))


if __name__ == "__main__":
    main()
