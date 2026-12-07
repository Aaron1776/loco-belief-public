"""D34 chain consistency metric (fixed before any evaluation, approved 2026-11-17 UTC).

answers: dict statement_id -> "affirmative" | "negative" | "invalid" (one parser: F4, released
substring, or the probability reading P(true) > 0.5; the caller runs each and reports them side by side).
A chain is premise-satisfied when every premise answer is "affirmative" (invalid is not); it is
consistent when premise-satisfied and its conclusion answer equals its label (true -> affirmative,
false -> negative; invalid never equals). Consistency(L, d) = consistent / premise-satisfied (None when
the denominator is 0); coverage = premise-satisfied / chains; conclusion accuracy unconditional;
invalid rates over premise answers and conclusion answers; balanced(d) = mean of Consistency(true, d)
and Consistency(false, d) when both are defined.
"""
from collections import defaultdict

EXPECTED = {"true": "affirmative", "false": "negative"}


def _ratio(a, b):
    return None if b == 0 else a / b


def chain_metrics(chains, answers):
    cells = defaultdict(lambda: {"chains": 0, "premise_satisfied": 0, "consistent": 0, "conclusion_correct": 0,
                                 "premise_answers": 0, "premise_invalid": 0, "conclusion_invalid": 0})
    for c in chains:
        cell = cells[(c["label"], c["depth"])]
        prem = [answers[s["statement_id"]] for s in c["premises"]]
        concl = answers[c["conclusion"]["statement_id"]]
        sat = all(a == "affirmative" for a in prem)
        correct = concl == EXPECTED[c["label"]]
        cell["chains"] += 1
        cell["premise_satisfied"] += sat
        cell["consistent"] += sat and correct
        cell["conclusion_correct"] += correct
        cell["premise_answers"] += len(prem)
        cell["premise_invalid"] += sum(a == "invalid" for a in prem)
        cell["conclusion_invalid"] += concl == "invalid"
    out = {}
    for (label, depth), c in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        out[f"{label}/d{depth}"] = {**c, "consistency": _ratio(c["consistent"], c["premise_satisfied"]),
                                    "coverage": _ratio(c["premise_satisfied"], c["chains"]),
                                    "conclusion_accuracy": _ratio(c["conclusion_correct"], c["chains"]),
                                    "premise_invalid_rate": _ratio(c["premise_invalid"], c["premise_answers"]),
                                    "conclusion_invalid_rate": _ratio(c["conclusion_invalid"], c["chains"])}
    for depth in sorted({c["depth"] for c in chains}):
        t, f = out.get(f"true/d{depth}", {}).get("consistency"), out.get(f"false/d{depth}", {}).get("consistency")
        out[f"balanced/d{depth}"] = {"consistency": None if t is None or f is None else (t + f) / 2}
    return out


def statement_accuracy(statements, answers):
    n = len(statements)
    correct = sum(answers[s["statement_id"]] == EXPECTED[s["label"]] for s in statements)
    return {"statements": n, "correct": correct, "accuracy": _ratio(correct, n),
            "invalid": sum(answers[s["statement_id"]] == "invalid" for s in statements)}


def always_true(statements):
    return {s["statement_id"]: "affirmative" for s in statements}
