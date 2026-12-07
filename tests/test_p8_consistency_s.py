"""Consistency-S, the post-hoc reading of D40 (d) (src/p8/consistency_s.py). CPU only.

A hand-built example with every case counted by hand; the D34 identities (true cells equal; false cells:
D34's premise-satisfied and consistent counts are the subclass-premise-satisfied chains with the
disjointness premise answered true, and those of them answered false at the conclusion) on the committed
Mondo chain set under random answers; undefined at denominator 0; pooled and balanced as D37 (h); a chain
of the wrong shape raises.
"""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ontology import metrics as M  # noqa: E402
from src.p6eval import onto_eval as O  # noqa: E402
from src.p8 import consistency_s as CS  # noqa: E402


def chain(cid, label, depth, sub, dis, concl):
    prem = [{"kind": "subclass", "statement_id": s} for s in sub] + ([{"kind": "disjoint", "statement_id": dis}] if dis else [])
    return {"chain_id": cid, "label": label, "depth": depth, "premises": prem, "conclusion": {"statement_id": concl}}


CHAINS = [chain("T1", "true", 1, ["a", "b"], None, "c"),
          chain("T2", "true", 1, ["a", "i"], None, "c"),          # subclass premise invalid: not satisfied
          chain("F1", "false", 1, ["a"], "e", "f"),              # satisfied, disjoint true, conclusion false
          chain("F2", "false", 1, ["a"], "g", "h"),              # satisfied, disjoint answered false, conclusion false
          chain("F3", "false", 1, ["i"], "e", "j"),              # not satisfied, disjoint true
          chain("F4", "false", 1, ["a"], "e", "k"),              # satisfied, disjoint true, conclusion true
          chain("F5", "false", 2, ["a", "n"], "e", "j")]         # subclass premise answered false
ANS = {"a": "affirmative", "b": "affirmative", "c": "affirmative", "e": "affirmative", "f": "negative", "g": "negative",
       "h": "negative", "i": "invalid", "j": "negative", "k": "affirmative", "n": "negative"}


def test_hand_built_example():
    cm = CS.chain_metrics_s(CHAINS, ANS)
    t, f, f2 = cm["true/d1"], cm["false/d1"], cm["false/d2"]
    assert (t["chains"], t["subclass_premise_satisfied"], t["consistent_s"], t["consistency_s"]) == (2, 1, 1, 1.0)
    assert (f["chains"], f["subclass_premise_satisfied"], f["consistent_s"]) == (4, 3, 2)
    assert f["consistency_s"] == 2 / 3
    assert (f["disjoint_answered_true"], f["disjoint_answered_true_among_s"], f["consistent_s_and_disjoint_true"]) == (3, 2, 1)
    assert (f2["chains"], f2["subclass_premise_satisfied"], f2["consistency_s"], f2["disjoint_answered_true"]) == (1, 0, None, 1)
    d34 = M.chain_metrics(CHAINS, ANS)
    assert (d34["false/d1"]["premise_satisfied"], d34["false/d1"]["consistent"], d34["false/d1"]["consistency"]) == (2, 1, 0.5)
    CS.check_against_d34(cm, d34)
    p = CS.pooled_s(cm)
    assert (p["false"]["subclass_premise_satisfied"], p["false"]["consistent_s"], p["false"]["chains"]) == (3, 2, 5)
    assert p["false"]["consistency_s"] == 2 / 3 and p["true"]["consistency_s"] == 1.0
    assert p["balanced"]["consistency_s"] == (1.0 + 2 / 3) / 2
    assert p["false"]["disjoint_answered_true"] == 4


def test_undefined_and_balanced_none():
    ans = dict(ANS, a="negative")
    p = CS.pooled_s(CS.chain_metrics_s(CHAINS, ans))
    assert p["false"]["consistency_s"] is None and p["balanced"]["consistency_s"] is None
    assert p["true"]["subclass_premise_satisfied"] == 0


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        CS.chain_metrics_s([chain("X", "true", 1, ["a"], "e", "c")], ANS)
    with pytest.raises(ValueError):
        CS.chain_metrics_s([chain("Y", "false", 1, ["a"], None, "c")], ANS)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_d34_identities_on_the_mondo_chains(seed):
    if not (ROOT / O.CHAINS).exists():
        pytest.skip("chain set not present")
    statements, chains, _ = O.load_data(ROOT)
    rng = random.Random(seed)
    w = [0.7, 0.2, 0.1] if seed != 2 else [0.95, 0.04, 0.01]  # seed 2: mostly true, so deep chains are satisfied
    ans = {s["statement_id"]: rng.choices(["affirmative", "negative", "invalid"], w)[0] for s in statements}
    cm = CS.chain_metrics_s(chains, ans)
    d34 = M.chain_metrics(chains, ans)
    CS.check_against_d34(cm, d34)
    p, pd = CS.pooled_s(cm), O.pooled(d34)
    assert p["true"]["consistency_s"] == pd["true"]["consistency"]
    assert p["false"]["disjoint_answered_true_among_s"] == pd["false"]["premise_satisfied"]
    assert sum(c["chains"] for c in cm.values()) == len(chains) == 1800
