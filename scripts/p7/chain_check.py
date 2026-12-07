"""D41 chain: the pass check after a smoke or a training of the second seed (D39 g conditions). CPU only.

  python scripts/p7/chain_check.py --run results/p7/<run id> --order <order json, same-seed reference>
      --python-order <order json, Phase 4 reference> --checklist <run checklist json> --epochs 5 [--mass]
      --out results/p7/checks/chain_check_<name>

Reads the generated files of scripts/p4/order_check.py, scripts/p4/smoke_checklist.py and the run's own
train_log (through scripts/p7/train_parts.run_table) and writes <out>.json. Conditions:
  hard (exit 1, the chain stops at once; D39 g stop conditions)
    exit       the run's "== exit=0" line
    order      full order rule against the published run with the same seeds (Phase 5 run 1 or 2): Python
               random and torch CPU hashes, per-batch formats and E1 batches equal at every epoch start compared
               (epochs 0 to --epochs - 1)
    finite     every batch loss finite (the checklist and every epoch of the parts table)
  soft (exit 3, the chain finishes this variant's evaluation, then stops and reports; D39 g)
    python     against Phase 4 run 2 or 3: Python random hash and per-batch formats equal at every epoch start
               compared (torch hashes differ by design and are reported)
    rescoring  every in-run score call re-scored with substring identity true, no re-scoring error
    mass       (--mass, trainings only) per-slot mass part of epoch 4 below that of epoch 0
Exit 0 when every condition holds. Numbers only.
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))


def _train_parts():
    spec = importlib.util.spec_from_file_location("p7_tp", REPO / "scripts/p7/train_parts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO = REPO
    return mod


def load(p):
    return json.loads((REPO / p).read_text())


def check(run, order, python_order, checklist, epochs, mass):
    want = list(range(epochs))
    o, po, ck = load(order), load(python_order), load(checklist)["runs"][0]
    parts = _train_parts().run_table(run)
    eps = {e["epoch"]: e for e in parts["epochs"]}
    py_ok = po["epochs_compared"] == want and all(e["hashes"]["python_random"]["equal"] and e["formats"]["equal"] for e in po["epochs"])
    res = {
        "hard": {
            "exit": any(line.startswith("== exit=0") for line in ck["exit_lines"]),
            "order": bool(o["same_order"]) and o["epochs_compared"] == want,
            "finite": bool(ck["all_losses_finite"]) and all(e["finite"] for e in parts["epochs"]),
        },
        "soft": {
            "python": py_ok,
            "rescoring": ck["rescored_substring_identity_true"] == ck["rescored_calls"] and ck["rescoring_errors"] == 0,
        },
        "measured": {
            "order_ref": o["ref"], "python_order_ref": po["ref"], "epochs_compared": o["epochs_compared"],
            "torch_cpu_equal_vs_python_ref": [e["hashes"]["torch_cpu"]["equal"] for e in po["epochs"]],
            "per_slot_mass": {str(k): v["per_slot_mass"] for k, v in sorted(eps.items())},
            "rescored": [ck["rescored_substring_identity_true"], ck["rescored_calls"], ck["rescoring_errors"]],
        },
    }
    if mass:
        res["soft"]["mass"] = 4 in eps and 0 in eps and eps[4]["per_slot_mass"] < eps[0]["per_slot_mass"]
    res["status"] = "hard_fail" if not all(res["hard"].values()) else ("soft_fail" if not all(res["soft"].values()) else "pass")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--python-order", required=True)
    ap.add_argument("--checklist", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--mass", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = check(args.run, args.order, args.python_order, args.checklist, args.epochs, args.mass)
    res["run"] = args.run
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[chain_check] {args.run}: {res['status']}; hard {res['hard']}; soft {res['soft']}")
    return {"pass": 0, "hard_fail": 1, "soft_fail": 3}[res["status"]]


if __name__ == "__main__":
    sys.exit(main())
