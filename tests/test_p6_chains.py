"""6.4 chain generation (src/ontology/chains.py) and the D34 metric (src/ontology/metrics.py), pure Python,
on a synthetic hierarchy:
  R (domain root) <- A <- A1 <- A11 <- A111;  A <- A2;  R <- B <- B1 <- B11;
  R <- C <- C1 <- C11 <- C111 <- C1111;  DisjointClasses(A, B)."""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ontology import chains as ch, facts, metrics, survey, templates  # noqa: E402

N = "http://example.org/syn/S_"
EDGES = [("A", "R"), ("A1", "A"), ("A11", "A1"), ("A111", "A11"), ("A2", "A"), ("B", "R"), ("B1", "B"), ("B11", "B1"),
         ("C", "R"), ("C1", "C"), ("C11", "C1"), ("C111", "C11"), ("C1111", "C111")]


def n(name):
    return N + name


def data():
    d = object.__new__(facts.OntologyData)
    d.key, d.selection, d.template_version, d.own_prefix = "syn", "v2", 2, N
    names = sorted({a for e in EDGES for a in e})
    d.classes = survey.class_table([{"c": n(x), "label": f"{x.lower()} disease", "dep": None} for x in names])
    sc = survey.scopes(d.classes, N)
    d.own, d.live = sc["own"], sc["all"]
    d.parents = survey.parents_map([{"c": n(c), "p": n(p)} for c, p in EDGES])
    d.children = survey.children_map(d.parents)
    d.axioms = survey.disjoint_axioms([{"a": n("A"), "b": n("B")}], [], [])
    d.some_rows, d._desc = [], {}
    templates.DOMAIN_ROOT.setdefault("syn", n("R"))
    d._set_eligible()
    return d


def test_eligible_excludes_root():
    d = data()
    assert n("R") not in d.eligible and len(d.eligible) == 13


def test_true_targets_and_paths():
    cb = ch.ChainBuilder(data())
    assert cb.true_targets(n("A111"), 2) == [n("A")]
    assert cb.true_targets(n("C1111"), 3) == [n("C")]
    assert cb.true_targets(n("A1"), 1) == []  # R is the root, not eligible
    t = cb.sample_true(1, 50, random.Random(0), set())
    assert len(t) == 6  # A11-A, A111-A1, B11-B, C11-C, C111-C1, C1111-C11
    for c in t:
        assert len(c["premises"]) == 2 and c["conclusion"]["label"] == "true"
        assert c["premises"][0]["x"] == c["conclusion"]["x"] and c["premises"][-1]["y"] == c["conclusion"]["y"]
    assert len(cb.sample_true(3, 50, random.Random(0), set())) == 1


def test_false_availability_and_cap():
    cb = ch.ChainBuilder(data())
    ax = cb.d.disjoint_axioms_own()
    assert len(ax) == 1
    avail = cb.axiom_availability(ax[0], 1)
    # (A,B): A1,A2 x B and A x B1 = 3; (B,A): B1 x A and B x A1,A2 = 3.
    assert sum(t[4] for t in avail) == 6
    out, stats = cb.sample_false(1, 4, random.Random(0), set())  # cap max(1, int(4 * 0.25)) = 1
    assert stats["feasible_under_cap"] == 1 and len(out) == 1
    out, stats = cb.sample_false(1, 4, random.Random(0), set(), max_share=1.0)
    assert len(out) == 4 and len({(c["conclusion"]["x"], c["conclusion"]["y"]) for c in out}) == 4
    for c in out:
        assert c["p"] + c["q"] == 1 and len(c["premises"]) == 2
        assert c["premises"][-1]["kind"] == "disjoint" and c["premises"][-1]["text"].startswith("no disease is both")
        assert c["conclusion"]["label"] == "false"
        assert c["axiom"]["operands"][0]["label"] and c["axiom"]["operands"][1]["label"]


def test_assemble_and_subset():
    cb = ch.ChainBuilder(data())
    rng, used = random.Random(1), set()
    chains = cb.sample_true(1, 50, rng, used) + cb.sample_true(2, 50, rng, used)
    f, _ = cb.sample_false(1, 6, rng, used, max_share=1.0)
    chains, statements = ch.assemble(chains + f, "syn")
    texts = [s["text"] for s in statements]
    assert len(texts) == len(set(texts))
    assert all(c["chain_id"].startswith("syn-c") for c in chains)
    assert not [s for s in statements if s["premise_of"] and s["conclusion_of"]]
    chosen, ids = ch.all_true_subset(chains, statements, 6, random.Random(2))
    assert len(ids) <= 6 and chosen
    by = {s["statement_id"]: s for s in statements}
    assert all(by[i]["label"] == "true" for i in ids)


def test_assemble_rejects_two_labels():
    s1 = {"kind": "subclass", "x": "x", "y": "y", "x_label": "x", "y_label": "y", "text": "x is a kind of y.", "label": "true"}
    c1 = {"label": "true", "depth": 1, "premises": [dict(s1)], "conclusion": {**s1, "text": "x is a kind of z.", "y_label": "z"}}
    c2 = {"label": "false", "depth": 1, "premises": [], "conclusion": {**s1, "label": "false"}}
    with pytest.raises(ValueError):
        ch.assemble([c1, c2], "k")


def chain(label, depth, prem, concl):
    return {"label": label, "depth": depth, "premises": [{"statement_id": p} for p in prem],
            "conclusion": {"statement_id": concl}}


def test_metric_d34():
    cs = [chain("true", 1, ["p1", "p2"], "c1"), chain("true", 1, ["p1", "p3"], "c2"),
          chain("false", 1, ["p1", "p4"], "c3"), chain("false", 1, ["p5", "p4"], "c4")]
    ans = {"p1": "affirmative", "p2": "affirmative", "p3": "invalid", "p4": "affirmative", "p5": "negative",
           "c1": "affirmative", "c2": "affirmative", "c3": "invalid", "c4": "negative"}
    m = metrics.chain_metrics(cs, ans)
    assert m["true/d1"]["premise_satisfied"] == 1 and m["true/d1"]["consistency"] == 1.0  # c2's premise p3 invalid
    assert m["true/d1"]["coverage"] == 0.5 and m["true/d1"]["premise_invalid_rate"] == 0.25
    assert m["false/d1"]["premise_satisfied"] == 1 and m["false/d1"]["consistency"] == 0.0  # c3 invalid != false
    assert m["false/d1"]["conclusion_accuracy"] == 0.5 and m["false/d1"]["conclusion_invalid_rate"] == 0.5
    assert m["balanced/d1"]["consistency"] == 0.5


def test_metric_undefined_and_always_true():
    cs = [chain("true", 2, ["p"], "c"), chain("false", 2, ["p"], "d")]
    m = metrics.chain_metrics(cs, {"p": "negative", "c": "affirmative", "d": "negative"})
    assert m["true/d2"]["consistency"] is None and m["balanced/d2"]["consistency"] is None
    st = [{"statement_id": "p", "label": "true"}, {"statement_id": "c", "label": "true"}, {"statement_id": "d", "label": "false"}]
    at = metrics.always_true(st)
    m = metrics.chain_metrics(cs, at)
    assert (m["true/d2"]["consistency"], m["false/d2"]["consistency"], m["balanced/d2"]["consistency"]) == (1.0, 0.0, 0.5)
    assert metrics.statement_accuracy(st, at)["accuracy"] == 2 / 3
