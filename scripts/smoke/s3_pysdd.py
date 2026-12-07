"""S3: compile an implication with PySDD and enumerate its models. CPU only.

Builds formulas the same way upstream `utils/constraints.py` does (balanced vtree, var_order 1..n)
and prints the raw dictionaries returned by `.models()`. A raw model that omits a variable is a
"partial" model: the trigger for the assignment-ordering bug E1. This test reports partial models
but does not fail on them; it fails only if the correctly completed models differ from brute force.

Usage: python scripts/smoke/s3_pysdd.py
"""
from importlib.metadata import version
from itertools import product

from pysdd.sdd import SddManager, Vtree

from _common import finish


def complete(model, n):
    """Fill missing variables with both values, keyed by variable index (no reliance on dict order)."""
    missing = [v for v in range(1, n + 1) if v not in model]
    out = []
    for combo in product([0, 1], repeat=len(missing)):
        full = dict(model)
        full.update(zip(missing, combo))
        out.append(tuple(full[v] for v in range(1, n + 1)))
    return out


def main():
    n = 2
    mgr = SddManager.from_vtree(Vtree(var_count=n, var_order=list(range(1, n + 1)), vtree_type="balanced"))
    a, b = mgr.vars
    cases = {
        "a -> b": ((-a | b), lambda x, y: (not x) or y),
        "(a -> b) & b": ((-a | b) & b, lambda x, y: ((not x) or y) and y),
        "(a -> b) & -a": ((-a | b) & -a, lambda x, y: ((not x) or y) and not x),
        "(a -> -b) & -b": ((-a | -b) & -b, lambda x, y: ((not x) or not y) and not y),
    }
    result = {"test": "S3", "pysdd_version": version("pysdd"), "cases": {}}
    checks = {}
    for name, (formula, truth) in cases.items():
        raw = [dict(m) for m in formula.models()]
        completed = sorted({t for m in raw for t in complete(m, n)})
        brute = sorted(t for t in product([0, 1], repeat=n) if truth(*t))
        result["cases"][name] = {
            "raw_models": [{str(k): v for k, v in m.items()} for m in raw],
            "raw_key_orders": [list(m.keys()) for m in raw],
            "partial_models": sum(len(m) < n for m in raw),
            "completed": [list(t) for t in completed],
            "brute_force": [list(t) for t in brute],
        }
        checks[f"{name} matches brute force"] = completed == brute
    result["implication_model_count"] = len(result["cases"]["a -> b"]["completed"])
    checks["implication has 3 models"] = result["implication_model_count"] == 3
    finish(result, checks)


if __name__ == "__main__":
    main()
