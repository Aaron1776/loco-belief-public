"""Phase 6.6 helper tests (src/p6eval/onto_eval.py; D37).

With the committed Mondo set: the data checks pass (4,647 statements, 1,800 chains, the all-true set of
831 chains and 2,633 statements), the all-true chains equal the seeded reselection of
src/ontology/chains.all_true_subset, the prompt list is the pinned templates in table order, and the
metric block on the always-true answers reproduces P6-onto's recorded always-true baseline. On
synthetic inputs: batching, the output, sidecar and substring-identity checks (pass and raise), the
answer sources, the pooled cell (D37 h) and the agreement count.
"""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ontology import chains as CH  # noqa: E402
from src.ontology import metrics as M  # noqa: E402
from src.ontology import templates as T  # noqa: E402
from src.p6eval import onto_eval as O  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return O.load_data(ROOT)


def test_data_checks_pass(data):
    st, ch, sha = data
    assert sha == O.EXPECTED_SHA
    rep = O.check_data(st, ch, sha, O.EXPECTED_SHA)
    assert rep["statements"] == 4647 and rep["chains"] == 1800
    assert rep["all_true_chains"] == 831 and rep["all_true_statements"] == 2633
    with pytest.raises(O.CheckError):
        O.check_data(st, ch, sha, {**sha, "chains": "0" * 64})
    with pytest.raises(O.CheckError):
        O.check_data(st[:-1], ch, sha)  # a statement of a chain is missing or the subset no longer counts


def test_all_true_chains_equal_the_seeded_reselection(data):
    st, ch, _ = data
    at, ids = O.all_true_chains(st, ch)
    chosen, chosen_ids = CH.all_true_subset(ch, st, O.ALL_TRUE_STATEMENTS, random.Random(1337 + 1))
    assert sorted(c["chain_id"] for c in at) == sorted(chosen)
    assert ids == sorted(chosen_ids)


@pytest.mark.parametrize("k", [0, 1])
def test_prompts_in_table_order(data, k):
    st, _, _ = data
    ps = O.prompts(st, k)
    assert len(ps) == 4647 and ps[0] == T.PROMPT_FORMATS[k]["prompt"].format(fact=st[0]["text"])
    assert ps[-1].endswith(f"Fact: {st[-1]['text']} Answer: ")
    assert O.labels(k) == (("true", "false") if k == 0 else ("yes", "no"))


def test_batches():
    b = O.batches(4647, 4)
    assert len(b) == 1162 and b[0] == (0, 4) and b[-1] == (4644, 4647)
    assert O.batches(8, 4) == [(0, 4), (4, 8)]


def _st(n):
    return [{"statement_id": f"s{i}", "text": f"fact {i}.", "kind": "subclass", "label": "true" if i % 2 else "false"} for i in range(n)]


def test_check_outputs():
    st = _st(5)
    rows = [{"statement_id": s["statement_id"], "prompt": T.prompt(0, s["text"])} for s in st]
    O.check_outputs(rows, st, 0)
    with pytest.raises(O.CheckError):
        O.check_outputs(rows[:-1], st, 0)
    with pytest.raises(O.CheckError):
        O.check_outputs([rows[1], rows[0]] + rows[2:], st, 0)
    with pytest.raises(O.CheckError):
        O.check_outputs(rows, st, 1)


def test_check_sidecar():
    lines = [[[1], [2], [3], [4]], [[5], [6], [7]]]
    assert O.check_sidecar(lines, 7, 4) == [[1], [2], [3], [4], [5], [6], [7]]
    with pytest.raises(O.CheckError):
        O.check_sidecar(lines[:1], 7, 4)
    with pytest.raises(O.CheckError):
        O.check_sidecar([[[1], [2], [3]], [[5], [6], [7], [8]]], 7, 4)


def test_substring_identity():
    rows = [{"classes": {"substring": "affirmative"}}, {"classes": {"substring": "negative"}}, {"classes": {"substring": "invalid"}}]
    O.check_substring_identity(rows, [1, 0, 0], 0)
    with pytest.raises(O.CheckError):
        O.check_substring_identity(rows, [1, 1, 0], 0)
    with pytest.raises(O.CheckError):
        O.check_substring_identity(rows, [1, 0], 0)


def test_generation_and_reading_classes():
    def piece(new_ids, aff, neg):
        return {1565: "affirmative", 2089: "negative"}.get(new_ids[0], "invalid")

    piece.needs_ids = True

    def text(prompt, answer, aff, neg):
        return "affirmative" if aff in answer else "invalid"

    c = O.generation_classes("p", " true", [1565, 13], 0, {"text": text, "piece": piece})
    assert c == {"text": "affirmative", "piece": "affirmative"}
    r = O.reading_classes({"pub_aff": 0.5, "ren_aff": 0.7, "argmax_id": 2089}, 0, piece)
    assert r == {"published": "negative", "renormalized": "affirmative", "argmax_first_token": "negative"}
    assert O.reading_classes({"pub_aff": 0.9, "ren_aff": 0.5, "argmax_id": 29900}, 0, piece)["argmax_first_token"] == "invalid"


def test_pooled():
    cm = {"true/d1": {"consistent": 2, "premise_satisfied": 4, "chains": 10, "conclusion_correct": 5, "conclusion_invalid": 1},
          "true/d2": {"consistent": 1, "premise_satisfied": 1, "chains": 10, "conclusion_correct": 3, "conclusion_invalid": 0},
          "false/d1": {"consistent": 0, "premise_satisfied": 0, "chains": 10, "conclusion_correct": 2, "conclusion_invalid": 4}}
    p = O.pooled(cm)
    assert p["true"]["consistency"] == 3 / 5 and p["true"]["premise_satisfied"] == 5 and p["true"]["chains"] == 20
    assert p["true"]["conclusion_accuracy"] == 8 / 20 and p["true"]["conclusion_invalid_rate"] == 1 / 20
    assert p["false"]["consistency"] is None and p["balanced"]["consistency"] is None


def test_metric_block_on_always_true_reproduces_p6_onto(data):
    st, ch, _ = data
    rec = json.loads((ROOT / "results/p6/chains/mondo_generation.json").read_text())["always_true_baseline"]
    b = O.metric_block(st, ch, M.always_true(st))
    assert b["chain_metrics"] == rec["chain_metrics"]
    assert b["statement_accuracy"] == rec["statement_accuracy_all"]
    assert b["all_true_subset"]["chain_metrics"] == rec["all_true_subset_chain_metrics"]
    assert b["all_true_subset"]["statement_accuracy"] == rec["all_true_subset_statement_accuracy"]
    assert b["pooled"]["true"]["consistency"] == 1.0 and b["pooled"]["false"]["consistency"] == 0.0
    assert b["pooled"]["balanced"]["consistency"] == 0.5
    assert b["premise_answers"]["invalid"] == 0 and b["conclusion_answers"]["affirmative"] == 1800
    assert sum(sum(v.values()) for v in b["answer_distribution"].values()) == 4647


def test_agreement():
    gen = [{"statement_id": "a", "first_id": 5}, {"statement_id": "b", "first_id": None}, {"statement_id": "c", "first_id": 7}]
    read = [{"statement_id": "a", "argmax_id": 5}, {"statement_id": "b", "argmax_id": 5}, {"statement_id": "c", "argmax_id": 8}]
    assert O.agreement(gen, read) == {"rows": 3, "with_first_id": 2, "equal": 1}
