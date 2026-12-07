"""V4: grounding branches and E1 / C29 frequency on the real calibration training constraints.

Builds the training constraints exactly as upstream does (dataset/beliefbank.py
Constraints.get_grounded_constraints on the calibration training facts), taking the training facts
from the frozen split of verification V11 (data/derived/splits.json, D14) instead of re-sampling.
Then, for each variant as the trainer feeds it (models/loco/trainer.py L252 to 269):
  implication, all: signs (s_antecedent, s_consequent), grounding (g_antecedent, g_consequent);
  negation:         signs (1, 1), no grounding;
it compares upstream sl() with the brute-force references R1 (code formula) and R2 (paper formula)
of src/diagnostics/sdd_e1.py on random probability vectors, and tallies the gradient direction of
every mismatch. It also counts the constraints scored through the signed negation clause (candidate
C29): a sign-0 fact in a variant that builds negation clauses.

Run through the D12 wrapper, which supplies the cwd-relative data/ paths upstream hard-codes:
  scripts/upstream_env.sh python /workspace/scripts/v4/grounding_bug_freq.py \
      --split-file /workspace/data/derived/splits.json --out results/v4/v4_grounding_bugfreq.json
"""
import argparse
import csv
import hashlib
import json
import os
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics import sdd_e1 as E  # noqa: E402

VARIANTS = ("implication", "negation", "all")
N_VECTORS = 8
P_LOW, P_HIGH = 0.05, 0.95


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def branch(sample):
    ga, gc = sample["g_antecedent"], sample["g_consequent"]
    if ga != -1 and gc == -1:
        return "antecedent_only"
    if ga == -1 and gc != -1:
        return "consequent_only"
    if ga != -1 and gc != -1:
        return "both"
    return "neither"


def trainer_inputs(variant, sample):
    """(signs, grounding) as models/loco/trainer.py passes them to sl() (L252 to 258)."""
    if variant == "negation":
        return (1, 1), None
    return (int(sample["s_antecedent"]), int(sample["s_consequent"])), \
        (int(sample["g_antecedent"]), int(sample["g_consequent"]))


def load_training_constraints(data_dir, split):
    """Upstream grounded constraints for the frozen calibration training facts, plus checks."""
    from dataset.beliefbank import Constraints, Facts  # upstream, via PYTHONPATH from the wrapper
    constraints_path = os.path.join(data_dir, "beliefbank", "constraints_v2.json")
    facts_path = os.path.join(data_dir, "beliefbank", "calibration_facts.json")
    constraints = Constraints(constraints_path=constraints_path, model_type="decoder")
    facts = Facts(constraints=constraints, facts_path=facts_path, model_type="decoder")
    by_key = {}
    for f in facts.get_whole_set():
        by_key.setdefault((f["subject"], f["predicate"]), []).append(f)
    train_keys = [tuple(k) for k in split["calibration"]["train"]]
    missing = [k for k in train_keys if k not in by_key]
    ambiguous = [k for k in train_keys if len(by_key.get(k, [])) > 1]
    if missing or ambiguous or len(set(train_keys)) != len(train_keys):
        raise SystemExit(f"split does not map onto calibration facts: missing {missing[:5]}, "
                         f"ambiguous {ambiguous[:5]}, duplicates {len(train_keys) - len(set(train_keys))}")
    train_facts = [by_key[k][0] for k in train_keys]
    samples = constraints.get_grounded_constraints(facts=train_facts, path=constraints_path)
    info = {"constraints_path": constraints_path, "facts_path": facts_path,
            "n_links_forward": len(constraints), "n_train_facts": len(train_facts),
            "n_training_constraints": len(samples)}
    return samples, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-file", required=True, help="frozen V11 split (data/derived/splits.json)")
    ap.add_argument("--split-source", default="", help="where the split file came from (branch@commit)")
    ap.add_argument("--data-dir", default=os.environ.get("LOCO_DATA_DIR"),
                    help="raw data directory (default: $LOCO_DATA_DIR set by scripts/upstream_env.sh)")
    ap.add_argument("--out", required=True, help="results JSON path, relative to the repo root")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    if not args.data_dir:
        raise SystemExit("--data-dir not given and LOCO_DATA_DIR not set (run through scripts/upstream_env.sh)")

    t0 = time.time()
    split = json.loads(Path(args.split_file).read_text())
    samples, info = load_training_constraints(args.data_dir, split)
    cm = E.load_upstream()()

    # Grounding branches (C11) and sign pairs.
    branch_counts = Counter(branch(s) for s in samples)
    branch_by_signs = Counter((branch(s), f"s{int(s['s_antecedent'])}{int(s['s_consequent'])}") for s in samples)
    grounding_values = Counter((branch(s), int(s["g_antecedent"]), int(s["g_consequent"])) for s in samples)

    per_variant, case_rows = {}, []
    for variant in VARIANTS:
        rng = np.random.default_rng(args.seed)
        n = E.N_VARS[variant]
        cases = defaultdict(lambda: {"n": 0, "raises": 0, "mm_R1": 0, "mm_R2": 0, "branch": Counter(),
                                     "push_R1": Counter(), "push_R2": Counter()})
        model_cache = {}
        for s in samples:
            signs, grounding = trainer_inputs(variant, s)
            key = E.case_id(variant, signs, grounding)
            if key not in model_cache:
                model_cache[key] = E.upstream_models(cm, variant, signs, grounding)
            vectors = [[float(x) for x in rng.uniform(P_LOW, P_HIGH, n)] for _ in range(N_VECTORS)]
            ev = E.evaluate(cm, variant, signs, grounding, vectors, models=model_cache[key])
            c = cases[key]
            c["n"] += 1
            c["branch"][branch(s)] += 1
            if ev["upstream_raises"]:
                c["raises"] += 1
                continue
            for ref in ("R1", "R2"):
                if ev[f"mismatch_{ref}"]:
                    c[f"mm_{ref}"] += 1
                    for row in ev["vectors"]:
                        if row[f"mismatch_{ref}"]:
                            pattern = ("upstream " + "".join(E.push(g) for g in row["upstream_grad"]) +
                                       f" | {ref} " + "".join(E.push(g) for g in row[f"{ref}_grad"]))
                            c[f"push_{ref}"][pattern] += 1
        total = len(samples)
        sign0 = sum(1 for s in samples if 0 in trainer_inputs(variant, s)[0])
        summary = {
            "n_training_constraints": total,
            "upstream_raises": sum(c["raises"] for c in cases.values()),
            "mismatch_R1": sum(c["mm_R1"] for c in cases.values()),
            "mismatch_R2": sum(c["mm_R2"] for c in cases.values()),
            "signed_negation_clause_C29": sign0 if variant in ("negation", "all") else 0,
            "sign0_fact_in_trainer_inputs": sign0,
        }
        for k in ("upstream_raises", "mismatch_R1", "mismatch_R2", "signed_negation_clause_C29"):
            summary[f"{k}_fraction"] = summary[k] / total if total else None
        mm_by_branch = Counter()
        for c in cases.values():
            if c["mm_R1"]:
                for b, k in c["branch"].items():
                    mm_by_branch[b] += k  # every constraint in a mismatching case mismatches (checked below)
        summary["mismatch_R1_by_branch"] = dict(mm_by_branch)
        summary["mismatch_R1_cases_all_or_none"] = all(c["mm_R1"] in (0, c["n"] - c["raises"]) for c in cases.values())
        summary["mismatch_R2_cases_all_or_none"] = all(c["mm_R2"] in (0, c["n"] - c["raises"]) for c in cases.values())
        per_variant[variant] = {"summary": summary, "cases": {
            k: {"n_constraints": c["n"], "upstream_raises": c["raises"], "mismatch_R1": c["mm_R1"],
                "mismatch_R2": c["mm_R2"], "branch": dict(c["branch"]),
                "push_patterns_R1": dict(c["push_R1"]), "push_patterns_R2": dict(c["push_R2"])}
            for k, c in sorted(cases.items())}}
        for k, c in sorted(cases.items()):
            case_rows.append({"variant": variant, "case": k, "n_constraints": c["n"],
                              "upstream_raises": c["raises"], "mismatch_R1": c["mm_R1"], "mismatch_R2": c["mm_R2"],
                              "branch": ";".join(f"{b}={v}" for b, v in sorted(c["branch"].items())),
                              "push_R1": ";".join(sorted(c["push_R1"])), "push_R2": ";".join(sorted(c["push_R2"]))})

    result = {
        "run_id": "v4_" + time.strftime("%Y%m%d-%H%M%S"),
        "phase": "2", "check": "V4",
        "variant": list(VARIANTS), "readout": None, "fixes": [], "train_format": None,
        "seed": args.seed, "config_path": None,
        "code_git_hash": os.environ.get("CODE_GIT_HASH", "unknown"),
        "upstream_commit": E.UPSTREAM_COMMIT,
        "env_lock": "env/lock-pysdd-0211-torch.txt",
        "machine": os.environ.get("LOCO_MACHINE", "unknown"),
        "environment": E.environment(),
        "split_file": {"path": args.split_file, "source": args.split_source, "sha256": sha256(args.split_file),
                       "calibration_train_size": len(split["calibration"]["train"])},
        "data_files_sha256": {Path(p).name: sha256(p) for p in (info["constraints_path"], info["facts_path"])},
        "data": info,
        "probability_vectors": {"per_constraint": N_VECTORS, "distribution": f"uniform[{P_LOW}, {P_HIGH}]",
                                "rng": f"numpy default_rng({args.seed}), restarted per variant, drawn in constraint order"},
        "tolerance": {"rel": 1e-9, "abs": 1e-12},
        "variables": E.VAR_NAMES,
        "push_legend": "per variable 1..n: '+' gradient step raises p_j, '-' lowers it, '0' no gradient",
        "branches": {"counts": dict(branch_counts),
                     "by_sign_pair": {f"{b}/{sp}": v for (b, sp), v in sorted(branch_by_signs.items())},
                     "by_grounding_values": {f"{b}/g{ga}{gc}": v for (b, ga, gc), v in sorted(grounding_values.items())}},
        "eval": per_variant,
        "wall_time_s": None,
        "peak_mem_gb": None,
    }
    result["wall_time_s"] = round(time.time() - t0, 2)
    result["peak_mem_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3)  # ru_maxrss is KiB on Linux
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    with open(out.with_name("v4_cases.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(case_rows[0]))
        w.writeheader()
        w.writerows(case_rows)
    print(json.dumps({"environment": result["environment"], "split_file": result["split_file"], "data": info,
                      "branches": result["branches"]["counts"], "wall_time_s": result["wall_time_s"],
                      "per_variant": {v: per_variant[v]["summary"] for v in VARIANTS}}, indent=1))


if __name__ == "__main__":
    main()
