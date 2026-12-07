"""E1 test (plan Appendix A), used by V3: upstream sl() versus brute-force weighted model counts.

Run inside the pysdd-0211-torch image (needs pysdd and torch):
  python -m pytest -p no:cacheprovider -rA tests/test_e1_ordering.py

(a) Harness self-checks, which must pass on every case:
    - R1 brute force equals pysdd's own WmcManager count for the same SDD,
    - the index-keyed completion of the raw .models() equals the R1 model set,
    - upstream sl() raises ValueError exactly when the formula has no models.
(b), (c) upstream sl() equals the R1 (code formula) and R2 (paper formula) references on the probe
    vectors. Cases recorded as mismatching in tests/expectations/e1_expected_mismatch_pysdd0211.json
    (written by scripts/v3/run_e1.py) are marked xfail(strict=True): the suite fails if a recorded
    mismatch disappears or a new one appears. With a different pysdd version, (b) and (c) are skipped.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import wmc as W  # noqa: E402
from src.diagnostics import sdd_e1 as E  # noqa: E402

EXPECT_PATH = REPO_ROOT / "tests" / "expectations" / "e1_expected_mismatch_pysdd0211.json"
EXPECTED = json.loads(EXPECT_PATH.read_text()) if EXPECT_PATH.exists() else None
CASES = list(E.grid())
IDS = [E.case_id(*c) for c in CASES]


@pytest.fixture(scope="module")
def cm():
    return E.load_upstream()()


# ---- (a) harness self-checks --------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_r1_bruteforce_equals_pysdd_wmc(cm, case):
    ctype, signs, grounding = case
    n = E.N_VARS[ctype]
    pred = E.code_predicate(*case)
    formula = E.compile_upstream(cm, *case)
    for p in E.probe_vectors(n):
        ref = W.wmc(pred, p, n)
        if formula.is_false():
            assert ref == 0
        else:
            assert E.sdd_wmc(formula, p) == pytest.approx(ref, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_index_completion_equals_r1_models(cm, case):
    ctype, _, _ = case
    n = E.N_VARS[ctype]
    r1 = sorted(W.models(E.code_predicate(*case), n))
    models = E.upstream_models(cm, *case)
    if models is None:
        assert r1 == []
        return
    raw, _ = models
    assert sorted({t for m in raw for t in W.complete_by_index(m, n)}) == r1


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_upstream_raises_iff_unsatisfiable(cm, case):
    ctype, _, _ = case
    n = E.N_VARS[ctype]
    p = E.probe_vectors(n)[0]
    if W.models(E.code_predicate(*case), n):
        E.upstream_sl(cm, *case, p)
    else:
        with pytest.raises(ValueError):
            E.upstream_sl(cm, *case, p)


# ---- (b), (c) upstream sl() versus the references -----------------------------------------------

def _params(ref):
    params = []
    for case, cid in zip(CASES, IDS):
        if EXPECTED is None:
            marks = [pytest.mark.skip(reason=f"{EXPECT_PATH.name} not written yet (run scripts/v3/run_e1.py)")]
        elif EXPECTED["pysdd_version"] != version("pysdd"):
            marks = [pytest.mark.skip(reason=f"expectations recorded for pysdd {EXPECTED['pysdd_version']}")]
        elif cid in EXPECTED["upstream_raises"]:
            marks = [pytest.mark.skip(reason="formula has no models; covered by test_upstream_raises_iff_unsatisfiable")]
        elif cid in EXPECTED[f"{ref}_mismatch"]:
            marks = [pytest.mark.xfail(strict=True, reason=f"recorded mismatch vs {ref} under pysdd {EXPECTED['pysdd_version']}")]
        else:
            marks = []
        params.append(pytest.param(case, id=cid, marks=marks))
    return params


def _check(cm, case, ref):
    ctype, _, _ = case
    n = E.N_VARS[ctype]
    pred = E.REFERENCES[ref](*case)
    for p in E.probe_vectors(n):
        up, _ = E.upstream_sl(cm, *case, p)
        want, _ = E.reference_loss(pred, p, n)
        assert E.losses_match(up, want), f"p={p}: upstream {up!r} vs {ref} {want!r}"


@pytest.mark.parametrize("case", _params("R1"))
def test_upstream_sl_matches_r1(cm, case):
    _check(cm, case, "R1")


@pytest.mark.parametrize("case", _params("R2"))
def test_upstream_sl_matches_r2(cm, case):
    _check(cm, case, "R2")
