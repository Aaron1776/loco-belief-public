"""Phase 5 tests for the log-space model counting flag (src/p5/log_wmc.py; D29 c, D30).

Needs pysdd and torch, so it runs in the container (skipped on the Mac):
  scripts/upstream_env.sh python -m pytest -p no:cacheprovider -rA /workspace/tests/test_p5_log_wmc.py
The real-path test at the end also needs transformers, the upstream package, the cached tokenizer
and the upstream data (scripts/upstream_env.sh), and is skipped without them.

Grid as tests/test_p4_wmc.py: 4 constraint types x 4 sign pairs x 10 groundings = 160 cases, 4
probability vectors each (src/diagnostics/sdd_e1.probe_vectors), float64. With the flag on, exp of
the log-space count equals (i) F1's count, read from F1's own sl() with upstream's EPS set to 0 in
memory (pytest monkeypatch on utils.constraints.EPS; the file is not edited), and (ii) the
brute-force count of src/wmc.py on reference R1 (F1 alone) or R2 (F1 with F6), within absolute
1e-12 plus relative 1e-9 (verification V3's tolerance); the gradients with respect to every p_j agree
with F1's within 1e-9 plus 1e-7 relative (tests/test_p4_wmc.py). The pairs are built two ways:
(log p, log1p(-p)) from the probability vectors, and log_softmax of random two-logit pairs.
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pysdd")
torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import fixes as FX  # noqa: E402
from src import wmc as W  # noqa: E402
from src.diagnostics import sdd_e1 as E  # noqa: E402
from src.p4 import observe as OB  # noqa: E402
from src.p5 import log_wmc as LW  # noqa: E402
from src.p5 import readout as RD  # noqa: E402

TYPES = ("implication", "inverse_implication", "negation", "all")
N_VARS = {"implication": 2, "inverse_implication": 2, "negation": 4, "all": 4}
CASES = [(t, s, g) for t in TYPES for s in E.SIGNS for g in E.GROUNDINGS]
IDS = [E.case_id(*c) for c in CASES]
assert len(CASES) == 160
FIX_SETS = (("F1",), ("F1", "F6"))


def reference(name, case):
    ctype, signs, grounding = case
    return E.REFERENCES[name]("implication" if ctype == "inverse_implication" else ctype, signs, grounding)


def satisfiable(name, case):
    return bool(W.models(reference(name, case), N_VARS[case[0]]))


def ref_name(fix_set):
    return "R2" if "F6" in fix_set else "R1"


@pytest.fixture(scope="module")
def upstream():
    return E.load_upstream()


def manager(fix_set, log_space):
    return FX.build_constraint_manager(list(fix_set), extra_mixins=(LW.LogSpaceWmcMixin,) if log_space else ())


def leaves_from_p(p):
    """(B=1, 1) float64 leaves, each with the pair (log p, log1p(-p)) attached."""
    out = []
    for x in p:
        t = torch.tensor([[float(x)]], dtype=torch.float64, requires_grad=True)
        setattr(t, RD.PAIR_ATTR, (torch.log(t), torch.log1p(-t)))
        out.append(t)
    return out


def call_sl(cm, case, leaves):
    ctype, signs, grounding = case
    kwargs = {"p1": leaves[0], "p2": leaves[1]}
    if N_VARS[ctype] == 4:
        kwargs.update(p1_not=leaves[2], p2_not=leaves[3])
    return cm.sl(batch_symbols=[list(signs)], batch_facts=None if grounding is None else [tuple(grounding)],
                 constraint=ctype, **kwargs)


def loss_and_grad(cm, case, p):
    leaves = leaves_from_p(p)
    loss = call_sl(cm, case, leaves)
    loss.backward()
    return loss.item(), [0.0 if leaf.grad is None else leaf.grad.item() for leaf in leaves]


def close(a, b, rel=1e-9, abs_tol=1e-12):
    return abs(a - b) <= abs_tol + rel * abs(b)


def grads_match(a, b):
    return all(abs(x - y) <= 1e-9 + 1e-7 * abs(y) for x, y in zip(a, b))


# ---- exp(log-space count) equals the F1 count and the brute-force reference --------------------------

@pytest.mark.parametrize("fix_set", FIX_SETS, ids=lambda x: "+".join(x))
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_log_space_count_equals_f1_count_and_bruteforce(upstream, monkeypatch, fix_set, case):
    import utils.constraints as UC

    n = N_VARS[case[0]]
    ls, f1 = manager(fix_set, True), manager(fix_set, False)
    pred = reference(ref_name(fix_set), case)
    if not satisfiable(ref_name(fix_set), case):
        with pytest.raises(ValueError):
            loss_and_grad(ls, case, E.probe_vectors(n)[0])
        return
    monkeypatch.setattr(UC, "EPS", 0.0)  # F1's sl() imports EPS at call time: its count without EPS
    for p in E.probe_vectors(n):
        got, got_grad = loss_and_grad(ls, case, p)
        want_f1, want_grad = loss_and_grad(f1, case, p)
        count = W.wmc(pred, [float(x) for x in p], n)
        assert close(math.exp(-got), math.exp(-want_f1)), f"p={p}: {got!r} vs F1 {want_f1!r}"
        assert close(math.exp(-got), count), f"p={p}: exp count {math.exp(-got)!r} vs brute force {count!r}"
        assert close(got, -math.log(count))
        assert grads_match(got_grad, want_grad), f"p={p}: gradient {got_grad} vs F1 {want_grad}"


@pytest.mark.parametrize("fix_set", FIX_SETS, ids=lambda x: "+".join(x))
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_pairs_from_two_logit_softmax(upstream, fix_set, case):
    n = N_VARS[case[0]]
    if not satisfiable(ref_name(fix_set), case):
        return
    cm = manager(fix_set, True)
    pred = reference(ref_name(fix_set), case)
    gen = torch.Generator().manual_seed(1337)
    for _ in range(4):
        logits = 4.0 * torch.randn(n, 2, generator=gen, dtype=torch.float64)
        lp = logits.log_softmax(-1)
        leaves = []
        for j in range(n):
            t = lp[j, 0].exp().reshape(1, 1)
            setattr(t, RD.PAIR_ATTR, (lp[j, 0].reshape(1, 1), lp[j, 1].reshape(1, 1)))
            leaves.append(t)
        got = call_sl(cm, case, leaves).item()
        count = W.wmc(pred, [float(x) for x in lp[:, 0].exp()], n)
        assert close(math.exp(-got), count)


# ---- no cap in log space; guards ---------------------------------------------------------------------

def test_extreme_probabilities_float32_no_cap(upstream):
    """implication, signs (1, 1), no grounding: P(a) = 1 - 4e-31 and P(b) = 4e-31 in float32. The
    EPS formulation (F1) gives the cap -log(1e-10) because 1 - p rounds to 0; log space gives
    -log(2 x 4e-31 + ...) from the pair, equal to the float64 reference."""
    case = ("implication", (1, 1), None)
    lg = torch.tensor([[70.0, 0.0], [0.0, 70.0]], dtype=torch.float32)  # rows a, b: (true, false) logits
    lp = lg.log_softmax(-1)
    leaves = []
    for j in range(2):
        t = lp[j, 0].exp().reshape(1, 1)
        setattr(t, RD.PAIR_ATTR, (lp[j, 0].reshape(1, 1), lp[j, 1].reshape(1, 1)))
        leaves.append(t)
    ls = call_sl(manager(("F1",), True), case, leaves)
    eps = call_sl(manager(("F1",), False), case, leaves)
    lp64 = lg.double().log_softmax(-1)
    terms = [lp64[0, 1] + lp64[1, 1], lp64[0, 1] + lp64[1, 0], lp64[0, 0] + lp64[1, 0]]  # models (0,0) (0,1) (1,1)
    want = -torch.logsumexp(torch.stack(terms), 0).item()
    assert torch.isfinite(ls) and abs(ls.item() - want) <= 1e-4 * abs(want)
    assert want > 60.0
    assert abs(eps.item() - (-math.log(1e-10))) < 1e-4  # the EPS cap


def test_missing_pair_raises(upstream):
    cm = manager(("F1",), True)
    leaves = [torch.tensor([[0.3]], dtype=torch.float64), torch.tensor([[0.6]], dtype=torch.float64)]
    with pytest.raises(RuntimeError):
        call_sl(cm, ("implication", (1, 1), None), leaves)


def test_manager_mro_and_flag_off_class(upstream):
    on = manager(("F1", "F6"), True)
    assert [c.__name__ for c in type(on).__mro__[:-1]] == ["FixedConstraintManager", "LogSpaceWmcMixin", "IndexWmcMixin",
                                                          "UnsignedNegationMixin", "ConstraintManager"]
    assert type(on).p5_mixins == ("LogSpaceWmcMixin",) and type(on).fix_ids == ("F1", "F6")
    off = manager(("F1", "F6"), False)
    assert not hasattr(type(off), "p5_mixins")
    assert [c.__name__ for c in type(off).__mro__[:-1]] == ["FixedConstraintManager", "IndexWmcMixin",
                                                           "UnsignedNegationMixin", "ConstraintManager"]


# ---- the real training path: QA.get_formula_beliefs, the trainer's epoch, the driver's wrappers ----

class StubLM(torch.nn.Module):
    """A tiny causal LM over the pinned vocabulary: embedding then a linear head; logits float32."""

    def __init__(self, vocab=32000, dim=4):
        super().__init__()
        g = torch.Generator().manual_seed(1337)
        self.emb = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab, dim, generator=g))
            self.head.weight.copy_(torch.randn(vocab, dim, generator=g))
            self.head.bias.zero_()

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.head(self.emb(input_ids)))


@pytest.mark.parametrize("ctype", ["implication", "all"])
def test_real_path_attribute_survives_to_sl(upstream, ctype, tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from src.diagnostics import common as C
    from src.fixes import f2_masked_readout as F2
    from src.p3 import train_released as TR

    try:
        tok = C.load_tokenizer()  # pad = eos, right padding, as upstream's quantized path
        C.ensure_paths()
        import models.loco.model as M
        from models.loco.trainer import Trainer
        from dataset.beliefbank import get_dataset
        train = get_dataset("decoder")["constraints"]["train"]
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream, tokenizer or data not available: {type(e).__name__}: {e}")
    from torch.utils.data import DataLoader

    fix_set = ["F1", "F6"] if ctype == "all" else ["F1"]
    qa = M.QA.__new__(M.QA)
    torch.nn.Module.__init__(qa)
    qa.model_hf_name = C.MODEL_ID
    qa.hf_models = {C.MODEL_ID: {"type": "decoder"}}
    qa.model, qa.tokenizer, qa.gpu_id = StubLM(), tok, "cpu"
    cm = FX.build_constraint_manager(fix_set, extra_mixins=(LW.LogSpaceWmcMixin,))
    seen = []
    orig = cm.sl  # the log-space sl; the spy sits under the E1 observer as the driver orders them

    def spy(*args, **kwargs):
        names = ("p1", "p2", "p1_not", "p2_not")
        got = {k: kwargs.get(k) for k in names}
        seen.append({k: (v is not None and RD.log_pair(v) is not None) for k, v in got.items() if v is not None})
        loss = orig(*args, **kwargs)
        # independent reference: float64 brute force on the same attached pairs
        need = ctype == "all"
        cols = [got[k] for k in (names if need else names[:2])]
        lt = torch.cat([RD.log_pair(c)[0] for c in cols], 1).double()
        lf = torch.cat([RD.log_pair(c)[1] for c in cols], 1).double()
        want = 0.0
        for i in range(lt.shape[0]):
            s = [int(x) for x in kwargs["batch_symbols"][i]]
            g = kwargs["batch_facts"][i]
            pred = E.REFERENCES["R2" if need else "R1"](ctype, tuple(s), tuple(int(x) for x in g))
            n = 4 if need else 2
            terms = [sum((lt[i, j] if z[j + 1] else lf[i, j]) for j in range(n)) for z in W.assignments(n) if pred(z)]
            want += -torch.logsumexp(torch.stack(terms), 0).item()
        assert abs(loss.item() - want) <= 1e-3 * max(1.0, abs(want))
        return loss

    cm.sl = spy
    e1_counts = []
    OB.observe_sl(cm, e1_counts.append)
    F2.uninstall()
    RD.uninstall()
    try:
        F2.install()
        RD.install("renormalized")
        tr = Trainer.__new__(Trainer)
        tr.model_net = tr.model = qa
        tr.constraint_mg, tr.constraint_type = cm, ctype
        tr.accumulation_steps, tr.gpu_id, tr.logging, tr.run_parallel, tr.wandb = 1, "cpu", False, False, None
        tr.optimizer = torch.optim.SGD(qa.parameters(), lr=0.0)
        rec = {"epochs": [], "fixes": fix_set, "score_calls": [], "checkpoints": [], "eval": {}}
        R = TR.Recorder(tmp_path, rec)
        R.batch_e1 = None
        import random as _random
        orig_choice = _random.choice
        TR.install_wrappers(tr, R)  # the driver's observers on epoch, log_step, random.choice
        try:
            loader = TR.FirstBatches(DataLoader(train, batch_size=8, shuffle=False), 2)
            tr.epoch(constraints=loader, epoch=0)
        finally:
            _random.choice = orig_choice  # install_wrappers replaced the module function
            R.train_log.close()
    finally:
        RD.uninstall()
        F2.uninstall()
    want_keys = {"p1", "p2", "p1_not", "p2_not"} if ctype == "all" else {"p1", "p2"}
    assert len(seen) == 2 and all(set(d) == want_keys and all(d.values()) for d in seen)
    assert len(e1_counts) == 2
    assert len(rec["epochs"]) == 1 and math.isfinite(rec["epochs"][0]["mean_loss"])
