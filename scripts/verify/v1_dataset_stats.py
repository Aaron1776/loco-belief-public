"""V1: dataset statistics vs paper (plan section 6, V1; paper facts in section 2.3).

Run through scripts/upstream_env.sh (cwd is a temp dir whose data/ points at data/raw/):
    scripts/upstream_env.sh python /workspace/scripts/verify/v1_dataset_stats.py

Uses the upstream loaders (dataset/beliefbank.py) unmodified. Seeds exactly as
upstream run.py does (random.seed(1337), torch.manual_seed(1337)) and then calls
get_dataset("decoder") as Trainer.prepare_data does, so the train/val split is the
one upstream would build without other RNG use in between (see V11).

Reports numbers only; no interpretation.
"""
import collections
import json
import os
import random
import re

import torch

import dataset.beliefbank as bb  # upstream, via PYTHONPATH
from _meta import Run

DATA = "data"  # relative to the temp cwd set by upstream_env.sh
BB = os.path.join(DATA, "beliefbank")
CONSTRAINTS_PATH = os.path.join(BB, "constraints_v2.json")

PAPER = {  # plan section 2.3 and paper Section 5.2, 5.4, Appendix B.1.1, Table 17
    "calibration.facts": 1072,
    "calibration.entities": 7,
    "calibration.antecedents": 796,
    "calibration.consequents": 276,
    "calibration.grounded_constraints": 14005,
    "silver.facts": 12636,
    "silver.entities": 85,
    "silver.antecedents": 9504,
    "silver.consequents": 3132,
    "silver.grounded_constraints": 169913,
    "abstract_implications": 2224,
    "entailmentbank.trees": 302,
    "entailmentbank.constraints": 805,
    "entailmentbank.statement_nodes_per_tree": 6.57,
    "entailmentbank.constraints_per_tree": 2.66,
    "entailmentbank.table17_total_statements": 2635,
    "class_balance.true_fraction_approx": 0.10,
}


def key(s):
    return (s["subject"], s["predicate"])


def compare(name, measured):
    """measured: a number, or a dict of candidate label -> number."""
    paper = PAPER[name]
    if isinstance(measured, dict):
        matches = [k for k, v in measured.items() if v == paper]
        return {"paper": paper, "measured": measured, "candidates_equal_to_paper": matches}
    return {"paper": paper, "measured": measured, "equal": measured == paper,
            "difference": (round(measured - paper, 6) if isinstance(measured, (int, float)) else None)}


def raw_fact_stats(path):
    with open(path) as f:
        facts = json.load(f)
    n = sum(len(v) for v in facts.values())
    yes = sum(1 for v in facts.values() for b in v.values() if b == "yes")
    values = collections.Counter(b for v in facts.values() for b in v.values())
    return {"facts": n, "entities": len(facts), "yes": yes, "true_fraction": round(yes / n, 6),
            "belief_values": dict(values)}


def link_stats(path):
    with open(path) as f:
        c = json.load(f)
    links = c["links"]
    fwd = [l for l in links if l["direction"] == "forward"]
    by_dir_weight = collections.Counter(f'{l["direction"]}:{l["weight"]}' for l in links)
    # upstream get_links: s_antecedent = weight.split("_")[0] == "yes"
    neg_ant = [l for l in fwd if l["weight"].split("_")[0] != "yes"]
    neg_con = [l for l in fwd if l["weight"].split("_")[1] != "yes"]
    pairs = collections.Counter((l["source"], l["target"]) for l in fwd)
    return {
        "top_level_keys": list(c.keys()),
        "nodes": len(c.get("nodes", [])),
        "links_total": len(links),
        "links_by_direction_and_weight": dict(by_dir_weight),
        "forward_links": len(fwd),
        "forward_unique_source_target_pairs": len(pairs),
        "forward_duplicate_pairs": sum(1 for v in pairs.values() if v > 1),
        "forward_negated_antecedent": len(neg_ant),
        "forward_negated_consequent": len(neg_con),
        "forward_distinct_antecedent_predicates": len({l["source"] for l in fwd}),
        "forward_distinct_consequent_predicates": len({l["target"] for l in fwd}),
    }


def split_stats(name, data_facts, constraints):
    complete = data_facts["complete"].samples
    train = data_facts["train"].samples
    test = data_facts["test"].samples  # T2: consequent-only facts
    val = data_facts["val"].samples if "val" in data_facts else None
    test_keys = {key(s) for s in test}
    t1 = [s for s in complete if key(s) not in test_keys]  # T1: all non-T2 facts, same rule as get_splits
    out = {
        "facts_complete": len(complete),
        "entities": len({s["subject"] for s in complete}),
        "T1_antecedent_facts": len(t1),
        "T2_consequent_only_facts": len(test),
        "train_split": len(train),
        "val_split": len(val) if val is not None else None,
        "val_split_note": None if val is not None else "get_dataset does not return a silver val split",
        "true_fraction": {
            "complete": round(sum(s["belief"] for s in complete) / len(complete), 6),
            "T1": round(sum(s["belief"] for s in t1) / len(t1), 6),
            "T2": round(sum(s["belief"] for s in test) / len(test), 6),
        },
        "train_subset_of_T1": {key(s) for s in train} <= {key(s) for s in t1},
    }
    if val is not None:
        out["train_plus_val_equals_T1"] = sorted(map(key, train + val)) == sorted(map(key, t1))
    grounded = {}
    for label, facts in (("whole_set", complete), ("T1", t1), ("train_split", train)):
        g = constraints.get_grounded_constraints(facts=facts, path=CONSTRAINTS_PATH)
        grounded[label] = len(g)
    out["grounded_constraints"] = grounded
    print(f"[{name}] facts={out['facts_complete']} entities={out['entities']} "
          f"T1={out['T1_antecedent_facts']} T2={out['T2_consequent_only_facts']} "
          f"train={out['train_split']} val={out['val_split']} grounded={grounded}")
    return out


def entailmentbank_stats(path, max_depth=5):
    trees = [json.loads(line) for line in open(path)]

    def summarize(ts):
        steps = [t["proof"].count("->") for t in ts]
        lengths = [t["length_of_proof"] for t in ts]
        n_trip = [len(t["meta"]["triples"]) for t in ts]
        n_int = [len(t["meta"]["intermediate_conclusions"]) for t in ts]
        sent_used = [len(set(re.findall(r"\bsent\d+\b", t["proof"]))) for t in ts]
        # upstream eval_entailmentbank.get_facts_entailmentbank (L34 to 39): triples + intermediates
        statements = []
        for t in ts:
            statements += list(t["meta"]["triples"].values()) + list(t["meta"]["intermediate_conclusions"].values())
        n = len(ts)
        return {
            "trees": n,
            "unique_ids": len({t["id"] for t in ts}),
            "sum_length_of_proof": sum(lengths),
            "sum_proof_steps_arrows": sum(steps),
            "length_of_proof_equals_arrow_count_all": all(a == b for a, b in zip(lengths, steps)),
            "sum_triples": sum(n_trip),
            "sum_intermediate_conclusions": sum(n_int),
            "sum_sent_ids_used_in_proof": sum(sent_used),
            "upstream_statements": len(statements),
            "upstream_statements_unique_strings": len(set(statements)),
            "mean_nodes_per_tree_triples_plus_intermediates": round((sum(n_trip) + sum(n_int)) / n, 4),
            "mean_nodes_per_tree_used_sents_plus_intermediates": round((sum(sent_used) + sum(n_int)) / n, 4),
            "mean_steps_per_tree": round(sum(lengths) / n, 4),
        }

    depth_hist = collections.Counter(t["depth_of_proof"] for t in trees)
    return {
        "lines": len(trees),
        "depth_of_proof_histogram": {str(k): depth_hist[k] for k in sorted(depth_hist)},
        "all": summarize(trees),
        f"depth_le_{max_depth}": summarize([t for t in trees if t["depth_of_proof"] <= max_depth]),
    }


def conceptnet_stats():
    out = {}
    cdir = os.path.join(DATA, "conceptnet")
    for fn in sorted(os.listdir(cdir)):
        p = os.path.join(cdir, fn)
        with open(p) as f:
            raw = f.read()
        obj = json.loads(raw)
        entry = {"bytes": len(raw.encode())}
        if fn == "constraints.json":
            entry["links"] = len(obj["links"])
            entry["links_by_direction_and_weight"] = dict(collections.Counter(
                f'{l["direction"]}:{l["weight"]}' for l in obj["links"]))
        else:
            entry["entities"] = len(obj)
            entry["facts"] = sum(len(v) for v in obj.values())
        if fn == "train_facts.json":
            entry["content"] = obj
            print(f"[conceptnet] train_facts.json ({entry['bytes']} bytes):\n{raw}")
        out[fn] = entry
    return out


def main():
    run = Run("v1_dataset_stats", out_subdir="v1")
    random.seed(1337)
    torch.manual_seed(1337)
    data = bb.get_dataset(model_type="decoder")  # as Trainer.prepare_data, models/loco/trainer.py L422
    constraints = data["constraints"]["all"]

    raw = {"calibration": raw_fact_stats(os.path.join(BB, "calibration_facts.json")),
           "silver": raw_fact_stats(os.path.join(BB, "silver_facts.json"))}
    links = link_stats(CONSTRAINTS_PATH)
    print(f"[links] {links}")
    cal = split_stats("calibration", data["facts"]["calibration"], constraints)
    cal["get_dataset_train_constraints"] = len(data["constraints"]["train"])
    sil = split_stats("silver", data["facts"]["silver"], constraints)
    eb = entailmentbank_stats(os.path.join(DATA, "entailmentbank", "test.jsonl"))
    print(f"[entailmentbank] {json.dumps(eb)}")
    cn = conceptnet_stats()

    ebd = eb["depth_le_5"]
    comparison = {
        "calibration.facts": compare("calibration.facts", raw["calibration"]["facts"]),
        "calibration.entities": compare("calibration.entities", raw["calibration"]["entities"]),
        "calibration.antecedents": compare("calibration.antecedents", cal["T1_antecedent_facts"]),
        "calibration.consequents": compare("calibration.consequents", cal["T2_consequent_only_facts"]),
        "calibration.grounded_constraints": compare("calibration.grounded_constraints", cal["grounded_constraints"]),
        "silver.facts": compare("silver.facts", raw["silver"]["facts"]),
        "silver.entities": compare("silver.entities", raw["silver"]["entities"]),
        "silver.antecedents": compare("silver.antecedents", sil["T1_antecedent_facts"]),
        "silver.consequents": compare("silver.consequents", sil["T2_consequent_only_facts"]),
        "silver.grounded_constraints": compare("silver.grounded_constraints", sil["grounded_constraints"]),
        "abstract_implications": compare("abstract_implications", {
            "forward_links": links["forward_links"],
            "forward_unique_pairs": links["forward_unique_source_target_pairs"],
            "links_total": links["links_total"]}),
        "entailmentbank.trees": compare("entailmentbank.trees", {
            "lines_all": eb["all"]["trees"], "unique_ids_all": eb["all"]["unique_ids"],
            "lines_depth_le_5": ebd["trees"]}),
        "entailmentbank.constraints": compare("entailmentbank.constraints", {
            "sum_length_of_proof_all": eb["all"]["sum_length_of_proof"],
            "sum_length_of_proof_depth_le_5": ebd["sum_length_of_proof"]}),
        "entailmentbank.statement_nodes_per_tree": compare("entailmentbank.statement_nodes_per_tree", {
            "triples_plus_intermediates_all": eb["all"]["mean_nodes_per_tree_triples_plus_intermediates"],
            "triples_plus_intermediates_depth_le_5": ebd["mean_nodes_per_tree_triples_plus_intermediates"],
            "used_sents_plus_intermediates_all": eb["all"]["mean_nodes_per_tree_used_sents_plus_intermediates"],
            "used_sents_plus_intermediates_depth_le_5": ebd["mean_nodes_per_tree_used_sents_plus_intermediates"]}),
        "entailmentbank.constraints_per_tree": compare("entailmentbank.constraints_per_tree", {
            "mean_steps_all": eb["all"]["mean_steps_per_tree"],
            "mean_steps_depth_le_5": ebd["mean_steps_per_tree"]}),
        "entailmentbank.table17_total_statements": compare("entailmentbank.table17_total_statements", {
            "upstream_statements_all": eb["all"]["upstream_statements"],
            "upstream_statements_depth_le_5": ebd["upstream_statements"],
            "unique_strings_all": eb["all"]["upstream_statements_unique_strings"]}),
        "class_balance.true_fraction_approx": compare("class_balance.true_fraction_approx", {
            "calibration": raw["calibration"]["true_fraction"],
            "silver": raw["silver"]["true_fraction"]}),
    }
    print("\n[comparison] name | paper | measured")
    for name, c in comparison.items():
        print(f"  {name} | {c['paper']} | {c['measured']}"
              + (f" | equal={c['equal']}" if "equal" in c else f" | equal candidates={c['candidates_equal_to_paper']}"))

    run.finish({
        "beliefbank": {"raw": raw, "links": links, "calibration": cal, "silver": sil},
        "entailmentbank_test": eb,
        "conceptnet": cn,
        "paper_comparison": comparison,
        "notes": [
            "T1/T2 follow upstream Facts.get_splits: T2 = predicate is a consequent and not an antecedent of any forward link; T1 = all other facts.",
            "Grounded constraints use upstream Constraints.get_grounded_constraints over three fact sets; the paper does not state which set its count uses.",
            "EntailmentBank statements follow upstream eval_entailmentbank.get_facts_entailmentbank (L34 to 39), reimplemented because importing that script loads a model.",
            "class_balance paper value is 'roughly 10%' (Section 5.1); equality is not expected.",
        ],
    })


if __name__ == "__main__":
    main()
