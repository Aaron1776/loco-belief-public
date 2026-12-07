"""7.1 (D39 a): training samples whose fact text fills more than one slot. CPU, no model.

The label-mass term counts one -log m per slot (D39 a), so a sample whose antecedent text equals its
consequent text carries two terms for one prompt text. This counts such samples in the training constraints
(upstream get_dataset("decoder")["constraints"]["train"], the set the trainer iterates) for the implication
slots (antecedent, consequent) and the negation slots (neg_antecedent, neg_consequent). Run through
scripts/upstream_env.sh (D12):
  scripts/upstream_env.sh python /workspace/scripts/p7/repeated_slots.py --out results/p7/checks/repeated_slots
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    C.ensure_paths()
    from dataset.beliefbank import get_dataset

    train = get_dataset("decoder")["constraints"]["train"]
    n = len(train)
    same_pos = same_neg = 0
    for i in range(n):
        r = train[i]
        same_pos += r["antecedent"] == r["consequent"]
        same_neg += r["neg_antecedent"] == r["neg_consequent"]
    rec = {"check": "7.1-repeated-slots", "training_constraints": n, "antecedent_equals_consequent": same_pos,
           "neg_antecedent_equals_neg_consequent": same_neg, "code_git_hash": C.git_hash()}
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(out.with_suffix(".json"), rec)
    print(f"[7.1] {json.dumps(rec)}")


if __name__ == "__main__":
    main()
