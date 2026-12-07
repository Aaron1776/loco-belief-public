"""V3: the E1 ordering bug under the pinned pysdd (plan section 6, Appendix A). CPU only.

For every case in the grid (constraint type x literal signs x ground labels), records the raw
dictionaries returned by upstream grounded_constraint(...).models(), their key order, the positional
fill-in that upstream sl() reads, and compares upstream sl() with the brute-force references R1
(code formula) and R2 (paper formula) on four probability vectors (src/diagnostics/sdd_e1.py).
Two harness self-checks run on every case: R1 brute force equals pysdd's own WmcManager count, and
the index-keyed completion of the raw models equals the R1 model set.

Usage (inside the pysdd-0211-torch container, from the repo root):
  python scripts/v3/run_e1.py --out results/v3/e1_pysdd0211.json \
      [--write-expectations tests/expectations/e1_expected_mismatch_pysdd0211.json]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src import wmc as W  # noqa: E402
from src.diagnostics import sdd_e1 as E  # noqa: E402


def run_case(cm, ctype, signs, grounding):
    n = E.N_VARS[ctype]
    vectors = E.probe_vectors(n)
    models = E.upstream_models(cm, ctype, signs, grounding)
    r1_pred = E.code_predicate(ctype, signs, grounding)
    rec = {"case": E.case_id(ctype, signs, grounding), "type": ctype, "signs": list(signs),
           "grounding": None if grounding is None else list(grounding), "n_vars": n}
    # Self-check 1: R1 brute force equals pysdd WmcManager (or both are zero for a false formula).
    formula = E.compile_upstream(cm, ctype, signs, grounding)
    if formula.is_false():
        rec["selfcheck_wmc"] = all(W.wmc(r1_pred, p, n) == 0 for p in vectors)
    else:
        rec["selfcheck_wmc"] = all(E.losses_match(E.sdd_wmc(formula, p), W.wmc(r1_pred, p, n), rel=1e-12)
                                   for p in vectors)
    # Self-check 2: index-keyed completion of the raw models equals the R1 model set.
    r1_models = sorted(W.models(r1_pred, n))
    if models is None:
        rec["selfcheck_completion"] = r1_models == []
        rec.update(raw_models=None, raw_key_orders=None, partial_models=None, filled_models=None)
    else:
        raw, aug = models
        completed = sorted({t for m in raw for t in W.complete_by_index(m, n)})
        rec["selfcheck_completion"] = completed == r1_models
        rec["raw_models"] = [{str(k): v for k, v in m.items()} for m in raw]
        rec["raw_key_orders"] = [list(m.keys()) for m in raw]
        rec["partial_models"] = sum(len(m) < n for m in raw)
        rec["filled_models"] = [{"key_order": list(m.keys()), "positional_values": list(m.values())} for m in aug]
    rec["r1_models"] = [list(t) for t in r1_models]
    rec["r2_models"] = [list(t) for t in W.models(E.paper_predicate(ctype, signs, grounding), n)]
    ev = E.evaluate(cm, ctype, signs, grounding, vectors, models=models)
    rec["upstream_raises"] = ev["upstream_raises"]
    rec["mismatch_R1"], rec["mismatch_R2"] = ev["mismatch_R1"], ev["mismatch_R2"]
    for row in ev["vectors"]:
        for key in [k for k in row if k.endswith("_grad")]:
            row[key.replace("_grad", "_push")] = [E.push(g) for g in row[key]]
    rec["vectors"] = ev["vectors"]
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results JSON path (relative to the repo root)")
    ap.add_argument("--write-expectations", help="also write the strict-xfail expectation file here")
    args = ap.parse_args()

    t0 = time.time()
    cm = E.load_upstream()()
    cases = [run_case(cm, *c) for c in E.grid()]
    ids = lambda key: [c["case"] for c in cases if c[key]]  # noqa: E731
    summary = {
        "n_cases": len(cases),
        "selfcheck_wmc_failures": [c["case"] for c in cases if not c["selfcheck_wmc"]],
        "selfcheck_completion_failures": [c["case"] for c in cases if not c["selfcheck_completion"]],
        "cases_with_partial_models": ids("partial_models"),
        "raw_key_orders_seen": sorted({str(o) for c in cases if c["raw_key_orders"] for o in c["raw_key_orders"]}),
        "upstream_raises": ids("upstream_raises"),
        "mismatch_R1": ids("mismatch_R1"),
        "mismatch_R2": ids("mismatch_R2"),
    }
    result = {
        "run_id": "v3_e1_" + time.strftime("%Y%m%d-%H%M%S"),
        "phase": "2", "check": "V3",
        "code_git_hash": os.environ.get("CODE_GIT_HASH", "unknown"),
        "env_lock": "env/lock-pysdd-0211-torch.txt",
        "machine": os.environ.get("LOCO_MACHINE", "unknown"),
        "environment": E.environment(),
        "seed": 1337,
        "probe_vectors": {n: E.probe_vectors(n) for n in (2, 4)},
        "tolerance": {"rel": 1e-9, "abs": 1e-12},
        "variables": E.VAR_NAMES,
        "summary": summary,
        "cases": cases,
        "wall_time_s": None,
    }
    result["wall_time_s"] = round(time.time() - t0, 2)
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")

    if args.write_expectations:
        exp = {"pysdd_version": E.environment()["pysdd"], "generated_by": "scripts/v3/run_e1.py",
               "source_results": args.out, "run_id": result["run_id"],
               "upstream_raises": summary["upstream_raises"],
               "R1_mismatch": summary["mismatch_R1"], "R2_mismatch": summary["mismatch_R2"]}
        p = REPO_ROOT / args.write_expectations
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(exp, indent=1) + "\n")

    print(json.dumps({"environment": result["environment"], "wall_time_s": result["wall_time_s"],
                      **{k: (v if not isinstance(v, list) else {"count": len(v), "ids": v}) for k, v in summary.items()}},
                     indent=1))


if __name__ == "__main__":
    main()
