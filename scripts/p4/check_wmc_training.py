"""4.1: the fixed constraint managers on the real calibration training constraints (CPU, no model).

The V4 procedure (scripts/v4/grounding_bug_freq.py, whose data loading and trainer-input functions
are reused unchanged) with the constraint manager built by src/fixes: for each variant as the
trainer feeds it (implication and all: signs and grounding; negation: signs (1, 1), no grounding)
and each of the 12,633 training constraints, sl() of the manager is compared on 8 random
probability vectors with the brute-force references R1 (the formula upstream compiles) and R2 (the
paper's formula) of src/diagnostics/sdd_e1.py, same tolerance as V3 and V4.

Managers: upstream (no fix, reproduces the V4 counts under the installed pysdd), F1, F6, F1+F6.
Also writes the list of E1-pattern training constraints (their index in the constraint list and
their texts), used to locate them in the training batches (verification 4.2).

Run through scripts/upstream_env.sh (D12):
  scripts/upstream_env.sh python /workspace/scripts/p4/check_wmc_training.py \
      --split-file /workspace/data/derived/splits.json --out results/p4/checks/wmc_training.json
"""
import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO_ROOT))

from src import fixes as FX  # noqa: E402
from src.diagnostics import common as C  # noqa: E402
from src.diagnostics import sdd_e1 as E  # noqa: E402
from src.p4 import observe as OB  # noqa: E402

_spec = importlib.util.spec_from_file_location("v4_grounding", REPO_ROOT / "scripts/v4/grounding_bug_freq.py")
V4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V4)

MANAGERS = ([], ["F1"], ["F6"], ["F1", "F6"])


def compare(cm, variant, samples, seed):
    """Counts of constraints whose sl() differs from R1 and from R2 on any of the probe vectors."""
    rng = np.random.default_rng(seed)
    n = E.N_VARS[variant]
    out = {"n": len(samples), "raises": 0, "mismatch_R1": 0, "mismatch_R2": 0, "mismatch_R1_cases": Counter(), "mismatch_R2_cases": Counter()}
    refs = {}
    for s in samples:
        signs, grounding = V4.trainer_inputs(variant, s)
        key = E.case_id(variant, signs, grounding)
        if key not in refs:
            refs[key] = {name: make(variant, signs, grounding) for name, make in E.REFERENCES.items()}
        vectors = [[float(x) for x in rng.uniform(V4.P_LOW, V4.P_HIGH, n)] for _ in range(V4.N_VECTORS)]
        bad = {"R1": False, "R2": False}
        try:
            for p in vectors:
                got, _ = E.upstream_sl(cm, variant, signs, grounding, p)  # calls cm.sl(), whatever its class
                for name, pred in refs[key].items():
                    want, _ = E.reference_loss(pred, p, n)
                    bad[name] = bad[name] or not E.losses_match(got, want)
        except ValueError:
            out["raises"] += 1
            continue
        for name in ("R1", "R2"):
            if bad[name]:
                out[f"mismatch_{name}"] += 1
                out[f"mismatch_{name}_cases"][key] += 1
    for name in ("R1", "R2"):
        out[f"mismatch_{name}_cases"] = dict(sorted(out[f"mismatch_{name}_cases"].items()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-file", required=True, help="frozen V11 split (data/derived/splits.json)")
    ap.add_argument("--data-dir", default=os.environ.get("LOCO_DATA_DIR"), help="raw data directory (default: $LOCO_DATA_DIR)")
    ap.add_argument("--out", required=True, help="results JSON path, relative to the repo root")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    if not args.data_dir:
        raise SystemExit("--data-dir not given and LOCO_DATA_DIR not set (run through scripts/upstream_env.sh)")

    t0 = time.time()
    split = json.loads(Path(args.split_file).read_text())
    samples, info = V4.load_training_constraints(args.data_dir, split)
    E.load_upstream()
    e1 = [{"index": i, "antecedent": s["antecedent"], "consequent": s["consequent"],
           "signs": [int(s["s_antecedent"]), int(s["s_consequent"])], "grounding": [int(s["g_antecedent"]), int(s["g_consequent"])]}
          for i, s in enumerate(samples)
          if OB.is_e1_pattern((int(s["s_antecedent"]), int(s["s_consequent"])), (int(s["g_antecedent"]), int(s["g_consequent"])))]
    result = {
        "run_id": "4.1_wmc_training", "phase": "4", "check": "4.1", "variant": list(V4.VARIANTS), "readout": None,
        "fixes": [m for m in MANAGERS], "seed": args.seed, "code_git_hash": C.git_hash(), "upstream_commit": E.UPSTREAM_COMMIT,
        "env_lock": os.environ.get("LOCO_ENV_LOCK", "env/lock-spark.txt"), "machine": os.environ.get("LOCO_MACHINE", "dgx-spark"),
        "environment": E.environment(),
        "split_file": {"path": args.split_file, "sha256": V4.sha256(args.split_file)},
        "data": info, "tolerance": {"rel": 1e-9, "abs": 1e-12},
        "probability_vectors": {"per_constraint": V4.N_VECTORS, "distribution": f"uniform[{V4.P_LOW}, {V4.P_HIGH}]",
                                "rng": f"numpy default_rng({args.seed}), restarted per manager and variant"},
        "e1_pattern_constraints": e1,
        "managers": {},
    }
    for ids in MANAGERS:
        name = "+".join(ids) if ids else "upstream"
        cm = FX.build_constraint_manager(ids)
        per = {}
        for variant in V4.VARIANTS:
            per[variant] = compare(cm, variant, samples, args.seed)
            print(f"[4.1] {name:8s} {variant:11s} n {per[variant]['n']} raises {per[variant]['raises']} "
                  f"mismatch R1 {per[variant]['mismatch_R1']} R2 {per[variant]['mismatch_R2']}", flush=True)
        result["managers"][name] = {"fix_ids": ids, "class": type(cm).__name__, "variants": per}
    result["wall_time_s"] = round(time.time() - t0, 2)
    result["peak_mem_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3)
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[4.1] E1-pattern training constraints: {len(e1)}; wrote {out}; wall {result['wall_time_s']} s")


if __name__ == "__main__":
    main()
