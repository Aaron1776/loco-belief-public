"""Phase 4 tests for the loss fixes F1 and F6 (plan section 8): the weighted model count of the
fixed constraint manager equals brute-force enumeration for every constraint type, every grounding
combination and every literal sign pattern.

Needs pysdd and torch, so it runs in the container (the module is skipped on the Mac):
  scripts/upstream_env.sh python -m pytest -p no:cacheprovider -rA /workspace/tests/test_p4_wmc.py

Grid: 4 constraint types (implication, inverse_implication, negation, all) x 4 sign pairs x 10
groundings (none, plus each of -1, 0, 1 for antecedent and consequent) = 160 cases, each on 4
probability vectors (the Appendix A vector plus 3 seeded ones), float64. References, both computed
by src/wmc.py with every lookup by variable index (src/diagnostics/sdd_e1.py):
  R1  the formula upstream grounded_constraint builds (signs applied before every clause),
  R2  the paper's formula (negation clauses on the unsigned fact variables).
inverse_implication is logically the implication (plan C12), so it uses the implication references.
Tolerance as verification V3: absolute 1e-12 plus relative 1e-9. No expectation file is used, so
the tests do not depend on the pysdd version.
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("pysdd")
torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import fixes as FX  # noqa: E402
from src import wmc as W  # noqa: E402
from src.diagnostics import sdd_e1 as E  # noqa: E402
from src.p4 import observe as OB  # noqa: E402

TYPES = ("implication", "inverse_implication", "negation", "all")
N_VARS = {"implication": 2, "inverse_implication": 2, "negation": 4, "all": 4}
CASES = [(t, s, g) for t in TYPES for s in E.SIGNS for g in E.GROUNDINGS]
IDS = [E.case_id(*c) for c in CASES]
assert len(CASES) == 160


def reference(name, case):
    ctype, signs, grounding = case
    return E.REFERENCES[name]("implication" if ctype == "inverse_implication" else ctype, signs, grounding)


def satisfiable(name, case):
    return bool(W.models(reference(name, case), N_VARS[case[0]]))


def sl_loss(cm, case, p):
    """cm.sl() for one sample with float64 leaves; returns (loss, gradient per variable)."""
    ctype, signs, grounding = case
    leaves = [torch.tensor([[float(x)]], dtype=torch.float64, requires_grad=True) for x in p]
    kwargs = {"p1": leaves[0], "p2": leaves[1]}
    if N_VARS[ctype] == 4:
        kwargs.update(p1_not=leaves[2], p2_not=leaves[3])
    loss = cm.sl(batch_symbols=[list(signs)], batch_facts=None if grounding is None else [tuple(grounding)],
                 constraint=ctype, **kwargs)
    loss.backward()
    return loss.item(), [0.0 if leaf.grad is None else leaf.grad.item() for leaf in leaves]


def grads_match(a, b):
    return all(abs(x - y) <= 1e-9 + 1e-7 * abs(y) for x, y in zip(a, b))


def e1_case(case):
    ctype, signs, grounding = case
    return ctype in ("implication", "inverse_implication") and OB.is_e1_pattern(signs, grounding)


@pytest.fixture(scope="module")
def upstream():
    return E.load_upstream()()


@pytest.fixture(scope="module")
def f1(upstream):
    return FX.build_constraint_manager(["F1"])


@pytest.fixture(scope="module")
def f6(upstream):
    return FX.build_constraint_manager(["F6"])


@pytest.fixture(scope="module")
def f1f6(upstream):
    return FX.build_constraint_manager(["F1", "F6"])


def check_against(cm, case, ref_name):
    n = N_VARS[case[0]]
    pred = reference(ref_name, case)
    if not satisfiable(ref_name, case):
        with pytest.raises(ValueError):
            sl_loss(cm, case, E.probe_vectors(n)[0])
        return
    for p in E.probe_vectors(n):
        got, got_grad = sl_loss(cm, case, p)
        want, want_grad = E.reference_loss(pred, p, n)
        assert E.losses_match(got, want), f"p={p}: {got!r} vs {ref_name} {want!r}"
        assert grads_match(got_grad, want_grad), f"p={p}: gradient {got_grad} vs {ref_name} {want_grad}"
        assert [E.push(g) for g in got_grad] == [E.push(g) for g in want_grad]


# ---- no fix: the unmodified upstream object ---------------------------------------------------------

def test_no_loss_fix_builds_the_upstream_class(upstream):
    cm = FX.build_constraint_manager([])
    assert type(cm) is type(upstream)
    assert type(FX.build_constraint_manager(["F1"])).__mro__[1].__name__ == "IndexWmcMixin"


def test_upstream_r1_mismatches_are_exactly_the_e1_pattern(upstream):
    """Baseline: under the installed pysdd, upstream sl() differs from R1 on the E1-pattern cases of
    the two-variable types and nowhere else (V3 found the same 4 implication cases under 0.2.11)."""
    bad = []
    for case, cid in zip(CASES, IDS):
        if not satisfiable("R1", case):
            continue
        n = N_VARS[case[0]]
        pred = reference("R1", case)
        if any(not E.losses_match(sl_loss(upstream, case, p)[0], E.reference_loss(pred, p, n)[0]) for p in E.probe_vectors(n)):
            bad.append(cid)
    assert bad == [cid for case, cid in zip(CASES, IDS) if e1_case(case)]
    assert len(bad) == 8  # 4 implication (V3) and the same 4 of inverse_implication


# ---- F1 ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_f1_equals_r1_bruteforce(f1, case):
    check_against(f1, case, "R1")


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_f1_is_bit_identical_to_upstream_outside_e1(upstream, f1, case):
    if not satisfiable("R1", case) or e1_case(case):
        pytest.skip("no model, or an E1 case (covered by test_f1_equals_r1_bruteforce)")
    for p in E.probe_vectors(N_VARS[case[0]]):
        assert sl_loss(f1, case, p) == sl_loss(upstream, case, p)


# ---- F6 ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_f1_and_f6_equal_r2_bruteforce(f1f6, case):
    check_against(f1f6, case, "R2")


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_f6_alone_equals_r2_except_on_e1(upstream, f6, case):
    if e1_case(case):
        # F6 does not touch the two-variable types: the E1 error stays, bit for bit
        for p in E.probe_vectors(N_VARS[case[0]]):
            assert sl_loss(f6, case, p) == sl_loss(upstream, case, p)
        return
    check_against(f6, case, "R2")


@pytest.mark.parametrize("ctype", ["negation", "all"])
@pytest.mark.parametrize("grounding", E.GROUNDINGS, ids=lambda g: "none" if g is None else "".join("x" if v == -1 else str(v) for v in g))
def test_f6_changes_nothing_for_positive_signs(upstream, f6, ctype, grounding):
    case = (ctype, (1, 1), grounding)
    if not satisfiable("R1", case):
        pytest.skip("no model")
    for p in E.probe_vectors(4):
        a, b = sl_loss(f6, case, p)[0], sl_loss(upstream, case, p)[0]
        assert E.losses_match(a, b)


# ---- inputs as the trainer passes them (trainer.py L249 to 269) -------------------------------------

@pytest.mark.parametrize("fix_ids", [["F1"], ["F6"], ["F1", "F6"]], ids=lambda x: "+".join(x))
@pytest.mark.parametrize("ctype", ["implication", "all", "negation"])
def test_trainer_shaped_batch(fix_ids, ctype, upstream):
    cm = FX.build_constraint_manager(fix_ids)
    ref_name = "R2" if "F6" in fix_ids else "R1"
    n = N_VARS[ctype]
    if ctype == "negation":  # trainer.py L253 to 254: signs all ones, no grounding
        cases = [(ctype, (1, 1), None)] * 5
    else:
        cases = [c for c in CASES if c[0] == ctype and c[2] is not None and satisfiable(ref_name, c)
                 and not (e1_case(c) and "F1" not in fix_ids)]
    gen = torch.Generator().manual_seed(1337)
    raw = (0.05 + 0.9 * torch.rand(len(cases), n, generator=gen, dtype=torch.float32)).requires_grad_(True)
    cols = [raw[:, j:j + 1] for j in range(n)]  # (B, 1) each, as gpt_get_target_probs returns
    kwargs = {"p1": cols[0], "p2": cols[1]}
    if n == 4:
        kwargs.update(p1_not=cols[2], p2_not=cols[3])
    if ctype == "negation":
        symbols, facts = torch.ones((len(cases), 2)), None
    else:
        symbols = torch.tensor([list(c[1]) for c in cases])
        facts = [tuple(c[2]) for c in cases]
    loss = cm.sl(batch_symbols=symbols, batch_facts=facts, constraint=ctype, **kwargs)
    want = sum(E.reference_loss(reference(ref_name, c), [float(x) for x in raw[i].tolist()], n)[0]
               for i, c in enumerate(cases))
    assert loss.dim() == 0 and loss.dtype == torch.float32
    assert abs(loss.item() - want) <= 1e-4 * max(1.0, abs(want))
    loss.backward()
    assert torch.isfinite(raw.grad).all() and (raw.grad != 0).any()
