"""5.1: the log-space model count on the real calibration training constraints (CPU, no model).

The 4.1 check (scripts/p4/check_wmc_training.py) repeated for the log-space manager of
--log-space-wmc (src/p5/log_wmc.py) composed over F1 (the F-IMP runs) and over F1 with F6 (the SUPER
runs). For each variant as the trainer feeds it (implication and all: signs and grounding; negation:
signs (1, 1), no grounding; data loading and trainer inputs from scripts/v4/grounding_bug_freq.py,
unchanged) and each of the 12,633 training constraints, on 8 probability vectors drawn uniformly from
[0.05, 0.95] (numpy default_rng(seed), restarted per manager and variant) plus 2 extreme vectors
(every p_j 1e-12, every p_j 1 - 1e-12), float64, with the pair (log p, log1p(-p)) attached:
  - exp(-loss) of the log-space manager against F1's own count, read from F1's sl() of the same
    composition without the log-space mixin with upstream's EPS set to 0 in memory
    (utils.constraints.EPS, which F1 imports at call time; the file is not edited);
  - exp(-loss) against the brute-force counts of references R1 and R2 (src/wmc.py through
    src/diagnostics/sdd_e1.py).
Agreement: absolute 1e-12 plus relative 1e-9 on the count (verification V3's tolerance). Counts of
constraints that differ, per manager, variant and comparison; numbers only.

Run through scripts/upstream_env.sh (D12):
  scripts/upstream_env.sh python /workspace/scripts/p5/check_log_wmc_training.py \
      --split-file /workspace/data/derived/splits.json --out results/p5/checks/log_wmc_training.json
"""
import argparse
import importlib.util
import json
import math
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
from src import wmc as W  # noqa: E402
from src.diagnostics import common as C  # noqa: E402
from src.diagnostics import sdd_e1 as E  # noqa: E402
from src.p5 import log_wmc as LW  # noqa: E402
from src.p5 import readout as RD  # noqa: E402

_spec = importlib.util.spec_from_file_location("v4_grounding", REPO_ROOT / "scripts/v4/grounding_bug_freq.py")
V4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V4)

MANAGERS = (["F1"], ["F1", "F6"])
EXTREMES = (1e-12, 1.0 - 1e-12)
TOL = {"rel": 1e-9, "abs": 1e-12}


def close(a, b):
    return abs(a - b) <= TOL["abs"] + TOL["rel"] * abs(b)


def sl_with_pairs(cm, variant, signs, grounding, p):
    import torch

    leaves = []
    for x in p:
        t = torch.tensor([[float(x)]], dtype=torch.float64)
        setattr(t, RD.PAIR_ATTR, (torch.log(t), torch.log1p(-t)))
        leaves.append(t)
    kw = {"p1": leaves[0], "p2": leaves[1]}
    if len(p) == 4:
        kw.update(p1_not=leaves[2], p2_not=leaves[3])
    return cm.sl(batch_symbols=[list(signs)], batch_facts=None if grounding is None else [tuple(grounding)],
                 constraint=variant, **kw).item()


def compare(ls, f1, variant, samples, seed):
    import utils.constraints as UC

    rng = np.random.default_rng(seed)
    n = E.N_VARS[variant]
    out = {"n": len(samples), "raises": 0, "vectors_per_constraint": V4.N_VECTORS + len(EXTREMES),
           "differ_from_F1_count": 0, "differ_from_R1": 0, "differ_from_R2": 0,
           "differ_from_F1_count_cases": Counter(), "differ_from_R1_cases": Counter(), "differ_from_R2_cases": Counter(),
           "max_abs_log_diff_vs_F1": 0.0}
    refs = {}
    saved = UC.EPS
    for s in samples:
        signs, grounding = V4.trainer_inputs(variant, s)
        key = E.case_id(variant, signs, grounding)
        if key not in refs:
            refs[key] = {name: make(variant, signs, grounding) for name, make in E.REFERENCES.items()}
        vectors = [[float(x) for x in rng.uniform(V4.P_LOW, V4.P_HIGH, n)] for _ in range(V4.N_VECTORS)]
        vectors += [[e] * n for e in EXTREMES]
        bad = {"F1_count": False, "R1": False, "R2": False}
        try:
            for p in vectors:
                got = sl_with_pairs(ls, variant, signs, grounding, p)
                UC.EPS = 0.0
                try:
                    want_f1 = sl_with_pairs(f1, variant, signs, grounding, p)
                finally:
                    UC.EPS = saved
                c_ls, c_f1 = math.exp(-got), math.exp(-want_f1)
                bad["F1_count"] = bad["F1_count"] or not close(c_ls, c_f1)
                out["max_abs_log_diff_vs_F1"] = max(out["max_abs_log_diff_vs_F1"], abs(got - want_f1))
                for name, pred in refs[key].items():
                    bad[name] = bad[name] or not close(c_ls, W.wmc(pred, p, n))
        except ValueError:
            out["raises"] += 1
            continue
        for name in bad:
            if bad[name]:
                out[f"differ_from_{name}"] += 1
                out[f"differ_from_{name}_cases"][key] += 1
    for name in ("F1_count", "R1", "R2"):
        out[f"differ_from_{name}_cases"] = dict(sorted(out[f"differ_from_{name}_cases"].items()))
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
    result = {
        "run_id": "5.1_log_wmc_training", "phase": "5", "check": "5.1", "variant": list(V4.VARIANTS), "readout": "renormalized",
        "seed": args.seed, "code_git_hash": C.git_hash(), "upstream_commit": E.UPSTREAM_COMMIT,
        "env_lock": os.environ.get("LOCO_ENV_LOCK", "env/lock-spark.txt"), "machine": os.environ.get("LOCO_MACHINE", "dgx-spark"),
        "environment": E.environment(),
        "split_file": {"path": args.split_file, "sha256": V4.sha256(args.split_file)},
        "data": info, "tolerance": TOL,
        "probability_vectors": {"uniform_per_constraint": V4.N_VECTORS, "distribution": f"uniform[{V4.P_LOW}, {V4.P_HIGH}]",
                                "extreme_vectors": list(EXTREMES),
                                "rng": f"numpy default_rng({args.seed}), restarted per manager and variant"},
        "managers": {},
    }
    for ids in MANAGERS:
        name = "LS+" + "+".join(ids)
        ls = FX.build_constraint_manager(ids, extra_mixins=(LW.LogSpaceWmcMixin,))
        f1 = FX.build_constraint_manager(ids)
        per = {}
        for variant in V4.VARIANTS:
            per[variant] = compare(ls, f1, variant, samples, args.seed)
            r = per[variant]
            print(f"[5.1] {name:9s} {variant:11s} n {r['n']} raises {r['raises']} differ F1 count {r['differ_from_F1_count']} "
                  f"R1 {r['differ_from_R1']} R2 {r['differ_from_R2']} max |log diff| vs F1 {r['max_abs_log_diff_vs_F1']:.3e}", flush=True)
        result["managers"][name] = {"fix_ids": ids, "class_mro": [c.__name__ for c in type(ls).__mro__[:-1]], "variants": per}
    result["wall_time_s"] = round(time.time() - t0, 2)
    result["peak_mem_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3)
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[5.1] wrote {out}; wall {result['wall_time_s']} s")


if __name__ == "__main__":
    main()
