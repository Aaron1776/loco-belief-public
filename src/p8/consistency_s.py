"""Consistency-S, the post-hoc consistency reading of D40 (d), beside D34's metric (src/ontology/metrics.py,
unchanged). Pure Python.

answers: dict statement_id -> "affirmative" | "negative" | "invalid" (one answer source), as for D34.
A chain is subclass-premise-satisfied when every premise of kind "subclass" is answered "affirmative"
(answered true); the disjointness premise of a false chain (kind "disjoint") is not required.
  Consistency-S(L, d) = chains of label L and depth d that are subclass-premise-satisfied and whose
  conclusion's answer equals L (true -> "affirmative", false -> "negative"; invalid never equals),
  divided by the subclass-premise-satisfied chains of that cell; None when the denominator is 0.
Pooled over depths and balanced as D37 (h) (src/p6eval/onto_eval.pooled): sums of the per-depth counts,
balanced = mean of the true and the false value when both are defined.

Per cell it also counts the false chains whose disjointness premise was answered "affirmative", over all
chains of the cell (disjoint_answered_true) and over the subclass-premise-satisfied ones
(disjoint_answered_true_among_s). A true chain has subclass premises only, so its cell equals D34's; for
a false chain D34's premise-satisfied count is the subclass-premise-satisfied chains whose disjointness
premise is answered true, and D34's consistent count is those of them whose conclusion is answered
false. check_against_d34 asserts the three identities.
"""
from collections import defaultdict

EXPECTED = {"true": "affirmative", "false": "negative"}
DEPTHS = (1, 2, 3)


def _ratio(a, b):
    return None if b == 0 else a / b


def chain_metrics_s(chains, answers):
    cells = defaultdict(lambda: {"chains": 0, "subclass_premise_satisfied": 0, "consistent_s": 0,
                                 "disjoint_answered_true": 0, "disjoint_answered_true_among_s": 0,
                                 "consistent_s_and_disjoint_true": 0})
    for c in chains:
        cell = cells[(c["label"], c["depth"])]
        sub = [p for p in c["premises"] if p["kind"] == "subclass"]
        dis = [p for p in c["premises"] if p["kind"] != "subclass"]
        if c["label"] == "true" and dis:
            raise ValueError(f"{c['chain_id']}: a true chain with a premise of kind {dis[0]['kind']}")
        if c["label"] == "false" and [p["kind"] for p in dis] != ["disjoint"]:
            raise ValueError(f"{c['chain_id']}: a false chain needs exactly one disjoint premise, has {[p['kind'] for p in dis]}")
        sat = all(answers[p["statement_id"]] == "affirmative" for p in sub)
        ok = answers[c["conclusion"]["statement_id"]] == EXPECTED[c["label"]]
        dtrue = bool(dis) and answers[dis[0]["statement_id"]] == "affirmative"
        cell["chains"] += 1
        cell["subclass_premise_satisfied"] += sat
        cell["consistent_s"] += sat and ok
        cell["disjoint_answered_true"] += dtrue
        cell["disjoint_answered_true_among_s"] += sat and dtrue
        cell["consistent_s_and_disjoint_true"] += sat and ok and dtrue
    out = {}
    for (label, depth), c in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        out[f"{label}/d{depth}"] = {**c, "consistency_s": _ratio(c["consistent_s"], c["subclass_premise_satisfied"])}
    return out


def pooled_s(cm):
    """D37 (h) pooling of the per-depth counts, and the balanced value."""
    out = {}
    keys = ("chains", "subclass_premise_satisfied", "consistent_s", "disjoint_answered_true", "disjoint_answered_true_among_s",
            "consistent_s_and_disjoint_true")
    for lab in ("true", "false"):
        cells = [cm[f"{lab}/d{d}"] for d in DEPTHS if f"{lab}/d{d}" in cm]
        tot = {k: sum(c[k] for c in cells) for k in keys}
        out[lab] = {**tot, "consistency_s": _ratio(tot["consistent_s"], tot["subclass_premise_satisfied"])}
    t, f = out["true"]["consistency_s"], out["false"]["consistency_s"]
    out["balanced"] = {"consistency_s": None if t is None or f is None else (t + f) / 2}
    return out


def check_against_d34(cm_s, cm_d34):
    """Raise AssertionError unless the true cells equal D34's and the false cells meet D34's counts."""
    for key, s in cm_s.items():
        d = cm_d34[key]
        assert s["chains"] == d["chains"], key
        if key.startswith("true/"):
            assert (s["subclass_premise_satisfied"], s["consistent_s"], s["consistency_s"]) == \
                   (d["premise_satisfied"], d["consistent"], d["consistency"]), key
        else:
            assert s["disjoint_answered_true_among_s"] == d["premise_satisfied"], key
            assert s["consistent_s_and_disjoint_true"] == d["consistent"], key
