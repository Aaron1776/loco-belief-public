"""P7 tests for the label-mass readout and loss (src/p7/mass_readout.py, src/p7/mass_wmc.py; D38, D39).

On stubs (everywhere): mass_target_probs returns p and the pair bit for bit equal to the renormalized
readout's, under right, left and no padding, and loco_log_mass equals log(P(label) + P(partner)) under the
full-vocabulary softmax at the read position.

With pysdd (container; skipped elsewhere), on the 160 cases of tests/test_p5_log_wmc.py (4 constraint types x
4 sign pairs x 10 groundings) and both fix sets: with weight 1 the mixin's loss equals the log-space count
computed directly from the full-vocabulary log-probabilities of the two labels (brute force over the
reference predicate's models), and its gradients with respect to the logits equal that direct loss's; for
any weight the loss is the log-space mixin's loss (bit for bit) plus weight x the mass part; a slot without
the mass attribute raises; an unsatisfiable formula raises as the log-space mixin does; a repeated slot
carries its own term. On the real path (QA.get_formula_beliefs with the readouts installed over a stub LM,
training constraints from the upstream data) the attribute reaches sl() and the loss equals the direct count.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.p5 import readout as RD  # noqa: E402
from src.p7 import mass_readout as MR  # noqa: E402

FORMATS_0_3 = [{"label": "true", "negative": "false"}, {"label": "yes", "negative": "no"},
               {"label": "correct", "negative": "incorrect"}, {"label": "right", "negative": "wrong"}]
PROMPTS = ["a b c d e f g", "a b c", "a", "a b c d e", "a b"]


class Enc(SimpleNamespace):
    def to(self, device):
        return self


class StubTokenizer:
    def __init__(self, padding_side="right"):
        self.padding_side, self.ids = padding_side, {}

    def encode(self, text):
        return [1] + [self.ids.setdefault(w, 3 + len(self.ids)) for w in text.split()]

    def __call__(self, texts, padding=True, return_tensors="pt"):
        rows = [self.encode(t) for t in texts]
        width = max(len(r) for r in rows)
        ids, mask = [], []
        for r in rows:
            fill = [2] * (width - len(r))
            ids.append(r + fill if self.padding_side == "right" else fill + r)
            mask.append([1] * len(r) + [0] * len(fill) if self.padding_side == "right" else [0] * len(fill) + [1] * len(r))
        return Enc(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class StubModel:
    def __call__(self, **kw):
        b, length = kw["input_ids"].shape
        g = torch.Generator().manual_seed(1337)
        return SimpleNamespace(logits=(3.0 * torch.randn(b, length, 50, generator=g)).requires_grad_(True))


@pytest.fixture(autouse=True)
def stub_partners(monkeypatch):
    monkeypatch.setattr(RD, "_PARTNERS", RD.partner_map(FORMATS_0_3))


@pytest.mark.parametrize("side", ["right", "left", "none"])
@pytest.mark.parametrize("fmt", FORMATS_0_3[:2])
def test_mass_readout_equals_renormalized_and_carries_the_mass(side, fmt):
    prompts = ["a b c", "d e f", "g h i"] if side == "none" else PROMPTS
    tok, model = StubTokenizer("right" if side == "none" else side), StubModel()
    targets = [fmt["label"]] * len(prompts)
    p = MR.mass_target_probs(model, tok, prompts, targets, "cpu")
    ref = RD.renormalized_target_probs(model, tok, prompts, targets, "cpu")
    assert torch.equal(p, ref)
    for a, b in zip(RD.log_pair(p), RD.log_pair(ref)):
        assert torch.equal(a, b)
    lm = MR.log_mass(p)
    assert lm.shape == (len(prompts), 1)
    enc = tok(prompts)
    from src.fixes import f2_masked_readout as F2

    idx = F2.last_token_index(enc.attention_mask)
    logits = model(input_ids=enc.input_ids).logits.detach()
    sm = logits[torch.arange(len(prompts)), idx].softmax(-1)
    a, b = tok.encode(fmt["label"])[1], tok.encode(fmt["negative"])[1]
    assert torch.allclose(lm[:, 0].detach().exp(), sm[:, a] + sm[:, b], rtol=1e-5, atol=1e-9)


# ---- with pysdd: the loss on the 160 cases ------------------------------------------------------------

TYPES = ("implication", "inverse_implication", "negation", "all")
N_VARS = {"implication": 2, "inverse_implication": 2, "negation": 4, "all": 4}
FIX_SETS = (("F1",), ("F1", "F6"))
V = 7  # vocabulary of the synthetic slots; ids 0 and 1 are the label and its partner


def _grid():
    try:
        from src.diagnostics import sdd_e1 as E
    except Exception:  # noqa: BLE001
        return [], [], None
    cases = [(t, s, g) for t in TYPES for s in E.SIGNS for g in E.GROUNDINGS]
    return cases, [E.case_id(*c) for c in cases], E


CASES, IDS, E = _grid()


@pytest.fixture(scope="module")
def upstream():
    pytest.importorskip("pysdd")
    if E is None:
        pytest.skip("sdd_e1 not importable")
    assert len(CASES) == 160
    return E.load_upstream()


def managers(fix_set, weight):
    from src import fixes as FX
    from src.p5 import log_wmc as LW
    from src.p7 import mass_wmc as MW

    ls = FX.build_constraint_manager(list(fix_set), extra_mixins=(LW.LogSpaceWmcMixin,))
    lm = FX.build_constraint_manager(list(fix_set), extra_mixins=(MW.constraint_manager_mixin(weight), LW.LogSpaceWmcMixin))
    return ls, lm


def slots(n, seed):
    """n slot tensors (B=1) from full-vocabulary logits, with the pair and the mass attached as the readout does."""
    g = torch.Generator().manual_seed(seed)
    logits = (4.0 * torch.randn(n, V, generator=g, dtype=torch.float64)).requires_grad_(True)
    out = []
    for j in range(n):
        at = logits[j:j + 1]
        pair = at[:, :2]
        lp = pair.log_softmax(-1)
        p = lp[:, 0:1].exp()
        setattr(p, RD.PAIR_ATTR, (lp[:, 0:1], lp[:, 1:2]))
        setattr(p, MR.MASS_ATTR, (torch.logsumexp(pair, -1) - torch.logsumexp(at, -1)).unsqueeze(-1))
        out.append(p)
    return logits, out


def call_sl(cm, case, leaves):
    ctype, signs, grounding = case
    kw = {"p1": leaves[0], "p2": leaves[1]}
    if N_VARS[ctype] == 4:
        kw.update(p1_not=leaves[2], p2_not=leaves[3])
    return cm.sl(batch_symbols=[list(signs)], batch_facts=None if grounding is None else [tuple(grounding)], constraint=ctype, **kw)


def direct(logits, case, fix_set):
    """-log of the count with P(true) and P(false) read from the full vocabulary (ids 0 and 1), brute force."""
    from src import wmc as W

    ctype, signs, grounding = case
    n = N_VARS[ctype]
    pred = E.REFERENCES["R2" if "F6" in fix_set else "R1"]("implication" if ctype == "inverse_implication" else ctype, signs, grounding)
    lv = logits.log_softmax(-1)
    terms = [sum((lv[j, 0] if z[j + 1] else lv[j, 1]) for j in range(n)) for z in W.assignments(n) if pred(z)]
    if not terms:
        return None
    return -torch.logsumexp(torch.stack(terms), 0)


def close(a, b, rel=1e-9, abs_tol=1e-10):
    return abs(a - b) <= abs_tol + rel * abs(b)


@pytest.mark.parametrize("fix_set", FIX_SETS, ids=lambda x: "+".join(x))
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_weight_one_equals_the_two_label_vocabulary_count(upstream, fix_set, case):
    n = N_VARS[case[0]]
    ls, lm = managers(fix_set, 1.0)
    for seed in (1337, 1338):
        logits, leaves = slots(n, seed)
        want = direct(logits, case, fix_set)
        if want is None:
            with pytest.raises(ValueError):
                call_sl(lm, case, leaves)
            return
        got = call_sl(lm, case, leaves)
        assert close(got.item(), want.item()), f"{got.item()!r} vs direct {want.item()!r}"
        g_got = torch.autograd.grad(got, logits, retain_graph=True)[0]
        g_want = torch.autograd.grad(want, logits)[0]
        assert torch.allclose(g_got, g_want, rtol=1e-7, atol=1e-9)
        parts = lm.last_parts
        assert parts["slots"] == n
        renorm = call_sl(ls, case, leaves)
        assert parts["sl_renormalized"] == renorm.item()
        assert close(parts["sl_renormalized"] + parts["sl_mass"], got.item())


@pytest.mark.parametrize("weight", [0.25, 2.0])
def test_weighted_loss_is_renormalized_plus_weight_times_mass(upstream, weight):
    case = CASES[0]
    n = N_VARS[case[0]]
    ls, lm = managers(("F1",), weight)
    logits, leaves = slots(n, 7)
    got = call_sl(lm, case, leaves)
    renorm = call_sl(ls, case, leaves)
    assert lm.last_parts["sl_renormalized"] == renorm.item()
    assert close(got.item(), renorm.item() + weight * lm.last_parts["sl_mass"])


def test_missing_mass_raises_and_weight_zero_has_no_mixin(upstream):
    from src.p7 import mass_wmc as MW

    case = CASES[0]
    _, lm = managers(("F1",), 1.0)
    _, leaves = slots(N_VARS[case[0]], 3)
    delattr(leaves[1], MR.MASS_ATTR)
    with pytest.raises(RuntimeError):
        call_sl(lm, case, leaves)
    with pytest.raises(ValueError):
        MW.constraint_manager_mixin(0.0)
    assert [c.__name__ for c in type(lm).__mro__[:-1]] == ["FixedConstraintManager", "LabelMassWeighted", "LabelMassMixin",
                                                           "LogSpaceWmcMixin", "IndexWmcMixin", "ConstraintManager"]


def test_repeated_slot_carries_its_own_term(upstream):
    """The same tensor in both slots of an implication sample: two mass terms, as two factors in the count."""
    case = ("implication", (1, 1), None)
    _, lm = managers(("F1",), 1.0)
    logits, leaves = slots(2, 11)
    call_sl(lm, case, [leaves[0], leaves[0]])
    lm0 = MR.log_mass(leaves[0]).item()
    assert close(lm.last_parts["sl_mass"], -2 * lm0)


# ---- the real training path ---------------------------------------------------------------------------

class StubLM(torch.nn.Module):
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
def test_real_path_mass_reaches_sl_and_equals_the_direct_count(upstream, ctype, monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from src import fixes as FX
    from src import wmc as W
    from src.diagnostics import common as C
    from src.fixes import f2_masked_readout as F2
    from src.p5 import log_wmc as LW
    from src.p7 import mass_wmc as MW

    try:
        tok = C.load_tokenizer()
        C.ensure_paths()
        import models.loco.model as M
        from models.loco.prompts import FORMATS
        from dataset.beliefbank import get_dataset
        train = get_dataset("decoder")["constraints"]["train"]
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream, tokenizer or data not available: {type(e).__name__}: {e}")
    monkeypatch.setattr(RD, "_PARTNERS", None)
    fix_set = ["F1", "F6"] if ctype == "all" else ["F1"]
    qa = M.QA.__new__(M.QA)
    torch.nn.Module.__init__(qa)
    qa.model_hf_name = C.MODEL_ID
    qa.hf_models = {C.MODEL_ID: {"type": "decoder"}}
    qa.model, qa.tokenizer, qa.gpu_id = StubLM(), tok, "cpu"
    F2.install(qa)
    RD.install("renormalized")
    MR.install()
    try:
        cm = FX.build_constraint_manager(fix_set, extra_mixins=(MW.constraint_manager_mixin(1.0), LW.LogSpaceWmcMixin))
        rows = [train[i] for i in range(6)]
        fmt = FORMATS[0]
        pr = lambda key: [fmt["prompt"].format(fact=r[key]) for r in rows]  # noqa: E731
        p1, p2 = qa.get_formula_beliefs(s1=pr("antecedent"), s2=pr("consequent"), label=fmt["label"])
        kw = {"p1": p1, "p2": p2}
        if ctype == "all":
            p1n, p2n = qa.get_formula_beliefs(s1=pr("neg_antecedent"), s2=pr("neg_consequent"), label=fmt["label"])
            kw.update(p1_not=p1n, p2_not=p2n)
        for v in kw.values():
            assert MR.log_mass(v) is not None and RD.log_pair(v) is not None
        symbols = [[int(r["s_antecedent"]), int(r["s_consequent"])] for r in rows]
        facts = [(int(r["g_antecedent"]), int(r["g_consequent"])) for r in rows]
        loss = cm.sl(batch_symbols=symbols, batch_facts=facts, constraint=ctype, **kw)
        # direct: P(true) and P(false) from the full vocabulary of each slot, brute force per sample
        cols = [kw[k] for k in ("p1", "p2", "p1_not", "p2_not") if k in kw]
        lt = torch.cat([RD.log_pair(c)[0] + MR.log_mass(c) for c in cols], 1).double()
        lf = torch.cat([RD.log_pair(c)[1] + MR.log_mass(c) for c in cols], 1).double()
        n = len(cols)
        want = 0.0
        for i in range(len(rows)):
            pred = E.REFERENCES["R2" if ctype == "all" else "R1"](ctype, tuple(symbols[i]), facts[i])
            terms = [sum((lt[i, j] if z[j + 1] else lf[i, j]) for j in range(n)) for z in W.assignments(n) if pred(z)]
            want += -torch.logsumexp(torch.stack(terms), 0).item()
        assert abs(loss.item() - want) <= 1e-3 * max(1.0, abs(want))
        assert cm.last_parts["slots"] == n * len(rows)
    finally:
        MR.uninstall()
        RD.uninstall()
        F2.uninstall()


# --log-grad-norm (7.1-gpu): the norms through reentrant gradient checkpointing, as upstream's 4-bit QA has it
# (peft prepare_model_for_kbit_training). A small model: a checkpointed segment with dropout over a weight W1,
# then W2 outside; the input requires grad, as peft's input hook makes it.

def _ckpt_model(seed):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.nn.Parameter(torch.randn(5, 6, generator=g, dtype=torch.float64))
    W2 = torch.nn.Parameter(torch.randn(6, 3, generator=g, dtype=torch.float64))
    x = torch.randn(4, 5, generator=g, dtype=torch.float64)
    return W1, W2, x


def _parts(W1, W2, x, ckpt):
    from torch.utils.checkpoint import checkpoint

    def seg(inp):
        return torch.nn.functional.dropout(torch.tanh(inp @ W1), p=0.3, training=True)

    xi = x.clone().requires_grad_(True)
    h = checkpoint(seg, xi, use_reentrant=True) if ckpt else seg(xi)
    out = h @ W2
    renorm = out.pow(2).sum()
    mass = -torch.log_softmax(out, -1)[:, 0].sum()
    return renorm, mass


def _plain_grads(W1, W2, x, part, rng):
    torch.set_rng_state(rng)
    renorm, mass = _parts(W1, W2, x, ckpt=False)
    return torch.autograd.grad({"r": renorm, "m": mass}[part], [W1, W2])


def test_autograd_grad_misses_parameters_inside_reentrant_checkpoint():
    W1, W2, x = _ckpt_model(0)
    torch.manual_seed(5)
    renorm, _ = _parts(W1, W2, x, ckpt=True)
    g = torch.autograd.grad(renorm, [W1, W2], retain_graph=True, allow_unused=True)
    assert g[0] is None and g[1] is not None  # the cause of the zeros in the 7.1-gpu smokes (W1 is inside)


@pytest.mark.parametrize("weight", [1.0, 0.5])
def test_part_grad_norms_through_reentrant_checkpoint(weight):
    from src.p7 import mass_wmc as MW

    W1, W2, x = _ckpt_model(1)
    torch.manual_seed(11)
    rng = torch.get_rng_state()
    renorm, mass = _parts(W1, W2, x, ckpt=True)
    prior = [torch.full_like(W1, 0.25), None]  # an accumulated gradient on W1, none on W2
    W1.grad, W2.grad = prior
    rng_before = torch.get_rng_state()
    got = MW.part_grad_norms(renorm, mass, weight, [W1, W2])
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert W1.grad is prior[0] and torch.equal(W1.grad, torch.full_like(W1, 0.25)) and W2.grad is None
    g_r = _plain_grads(W1, W2, x, "r", rng)
    g_m = _plain_grads(W1, W2, x, "m", rng)
    norm = lambda gs: float(sum((t ** 2).sum() for t in gs)) ** 0.5  # noqa: E731
    assert got["grad_norm_renormalized"] > 0 and got["grad_norm_mass"] > 0
    assert close(got["grad_norm_renormalized"], norm(g_r), rel=1e-12)
    assert close(got["grad_norm_mass"], norm(g_m), rel=1e-12)
    assert close(got["grad_norm_total"], norm([a + weight * b for a, b in zip(g_r, g_m)]), rel=1e-10)
    # the trainer's backward afterwards gives what it gives without the logging
    (renorm + weight * mass).backward()
    W1_ref, W2_ref, _ = _ckpt_model(1)
    torch.set_rng_state(rng)
    r2, m2 = _parts(W1_ref, W2_ref, x, ckpt=True)
    W1_ref.grad = torch.full_like(W1_ref, 0.25)
    (r2 + weight * m2).backward()
    assert torch.equal(W1.grad, W1_ref.grad) and torch.equal(W2.grad, W2_ref.grad)


def test_mixin_logs_the_part_norms(upstream):
    from src.p7 import mass_wmc as MW

    case = CASES[0]
    n = N_VARS[case[0]]
    ls, lm = managers(("F1",), 1.0)
    logits, leaves = slots(n, 3)
    lm.grad_params = [logits]
    loss = call_sl(lm, case, leaves)
    parts = lm.last_parts
    assert logits.grad is None
    renorm = call_sl(ls, case, leaves)
    mass = -MW.log_masses(leaves).sum()
    (g_r,) = torch.autograd.grad(renorm, [logits], retain_graph=True)
    (g_m,) = torch.autograd.grad(mass, [logits], retain_graph=True)
    assert close(parts["grad_norm_renormalized"], float(g_r.norm()))
    assert close(parts["grad_norm_mass"], float(g_m.norm()))
    assert close(parts["grad_norm_total"], float((g_r + g_m).norm()))
    assert parts["grad_norm_mass"] > 0 and torch.isfinite(loss)
