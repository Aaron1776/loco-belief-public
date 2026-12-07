"""Phase 5 tests for the readout flag (src/p5/readout.py; D29 c, D30).

On stubs (CPU, everywhere): the renormalized readout reads the two label logits at F2's position
(last non-padding token from the attention mask, right, left or no padding), passes the mask to the
forward call, returns P(label) with the (B, 1) shape of the published readout, attaches the pair
(log P(label), log P(partner)) with P(label) + P(partner) = 1, and lets the gradient reach the
logits. With the pinned tokenizer and the upstream package (container, through
scripts/upstream_env.sh; skipped elsewhere): the gathered ids for formats 0 to 3 and both labels
equal verification V5's and the id F2 gathers for the label; installation over F2 and back.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fixes import f2_masked_readout as F2  # noqa: E402
from src.p5 import readout as RD  # noqa: E402

BOS, PAD, VOCAB = 1, 2, 50
FORMATS_0_3 = [{"label": "true", "negative": "false"}, {"label": "yes", "negative": "no"},
               {"label": "correct", "negative": "incorrect"}, {"label": "right", "negative": "wrong"}]
# verification V5: first token after BOS of each label tokenized standalone, pinned tokenizer
V5_IDS = {0: (1565, 2089), 1: (4874, 694), 2: (1959, 10240), 3: (1492, 2743)}


class Enc(SimpleNamespace):
    def to(self, device):
        return self


class StubTokenizer:
    """Whitespace tokenizer: BOS, then one id per word (stable per word), padded to the batch maximum."""

    def __init__(self, padding_side="right"):
        self.padding_side = padding_side
        self.ids = {}

    def encode(self, text):
        return [BOS] + [self.ids.setdefault(w, 3 + len(self.ids)) for w in text.split()]

    def __call__(self, texts, padding=True, return_tensors="pt"):
        rows = [self.encode(t) for t in texts]
        width = max(len(r) for r in rows)
        ids, mask = [], []
        for r in rows:
            fill = [PAD] * (width - len(r))
            ids.append(r + fill if self.padding_side == "right" else fill + r)
            mask.append([1] * len(r) + [0] * len(fill) if self.padding_side == "right" else [0] * len(fill) + [1] * len(r))
        return Enc(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class StubModel:
    """Fixed pseudo-random logits per (row, position), as a leaf with requires_grad; records calls."""

    def __init__(self, scale=1.0):
        self.calls = []
        self.scale = scale
        self.last_logits = None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        b, length = kwargs["input_ids"].shape
        gen = torch.Generator().manual_seed(1337)
        self.last_logits = (self.scale * torch.randn(b, length, VOCAB, generator=gen)).requires_grad_(True)
        return SimpleNamespace(logits=self.last_logits)


PROMPTS = ["a b c d e f g", "a b c", "a", "a b c d e", "a b"]


@pytest.fixture(autouse=True)
def stub_partners(monkeypatch):
    monkeypatch.setattr(RD, "_PARTNERS", RD.partner_map(FORMATS_0_3))


def test_partner_map_is_symmetric_and_rejects_conflicts():
    m = RD.partner_map(FORMATS_0_3)
    assert m == {"true": "false", "false": "true", "yes": "no", "no": "yes", "correct": "incorrect",
                 "incorrect": "correct", "right": "wrong", "wrong": "right"}
    with pytest.raises(ValueError):
        RD.partner_map(FORMATS_0_3 + [{"label": "true", "negative": "no"}])


@pytest.mark.parametrize("side", ["right", "left", "none"])
@pytest.mark.parametrize("label", ["true", "false", "yes"])
def test_renormalized_readout_on_stubs(side, label):
    prompts = ["a b c", "d e f", "g h i"] if side == "none" else PROMPTS
    tok, model = StubTokenizer("right" if side == "none" else side), StubModel()
    targets = [label] * len(prompts)
    p = RD.renormalized_target_probs(model=model, tokenizer=tok, inputs=prompts, targets=targets, gpu_id="cpu")
    enc = tok(prompts)
    assert len(model.calls) == 1
    assert torch.equal(model.calls[0]["attention_mask"], enc.attention_mask)
    assert torch.equal(model.calls[0]["input_ids"], enc.input_ids)
    assert p.shape == (len(prompts), 1)
    pair = RD.log_pair(p)
    assert pair is not None and pair[0].shape == (len(prompts), 1) and pair[1].shape == (len(prompts), 1)
    lp_label, lp_other = pair
    assert torch.equal(p, lp_label.exp())
    assert torch.allclose(lp_label.exp() + lp_other.exp(), torch.ones_like(p), atol=1e-6)
    a, b = tok.encode(label)[1], tok.encode(RD.partners()[label])[1]
    logits = model.last_logits.detach()
    idx = F2.last_token_index(enc.attention_mask)
    for row, prompt in enumerate(prompts):
        pos = (len(tok.encode(prompt)) - 1) if side == "right" else enc.input_ids.shape[1] - 1
        assert int(idx[row]) == pos
        want = torch.stack((logits[row, pos, a], logits[row, pos, b])).log_softmax(-1)
        assert torch.allclose(lp_label[row, 0], want[0]) and torch.allclose(lp_other[row, 0], want[1])


def test_published_value_is_not_the_renormalized_one():
    tok = StubTokenizer("right")
    pub = F2.masked_target_probs(StubModel(), tok, PROMPTS, ["true"] * 5, "cpu")
    ren = RD.renormalized_target_probs(StubModel(), tok, PROMPTS, ["true"] * 5, "cpu")
    assert RD.log_pair(pub) is None
    assert not torch.allclose(pub, ren)  # full-vocabulary softmax against the two-label one


def test_gradient_reaches_the_logits_through_both_entries_of_the_pair():
    tok, model = StubTokenizer("right"), StubModel()
    p = RD.renormalized_target_probs(model, tok, PROMPTS, ["true"] * 5, "cpu")
    lp_label, lp_other = RD.log_pair(p)
    (lp_label.sum() + 2.0 * lp_other.sum()).backward()
    g = model.last_logits.grad
    a, b = tok.encode("true")[1], tok.encode("false")[1]
    idx = F2.last_token_index(tok(PROMPTS).attention_mask)
    rows = torch.arange(len(PROMPTS))
    assert (g[rows, idx, a] != 0).all() and (g[rows, idx, b] != 0).all()
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask[rows, idx, a] = True
    mask[rows, idx, b] = True
    assert (g[~mask] == 0).all()  # nothing but the two label logits at the readout position


def test_extreme_logits_keep_the_pair_finite():
    tok = StubTokenizer("right")
    p = RD.renormalized_target_probs(StubModel(scale=200.0), tok, PROMPTS, ["true"] * 5, "cpu")
    lp_label, lp_other = RD.log_pair(p)
    assert torch.isfinite(lp_label).all() and torch.isfinite(lp_other).all()
    assert torch.allclose(torch.logaddexp(lp_label, lp_other), torch.zeros_like(lp_label), atol=1e-5)


def test_label_without_partner_raises():
    with pytest.raises(ValueError):
        RD.renormalized_target_probs(StubModel(), StubTokenizer(), PROMPTS, ["maybe"] * 5, "cpu")


def test_unknown_readout_value_raises():
    with pytest.raises(ValueError):
        RD.install("softmax")


# ---- pinned tokenizer and upstream package (container) ---------------------------------------------

def _upstream_model_module():
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    try:
        import models.loco.model as M
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream models.loco.model not importable here: {type(e).__name__}")
    return M


@pytest.fixture(scope="module")
def llama_tokenizer():
    pytest.importorskip("transformers")
    from src.diagnostics import common as C

    try:
        return C.load_tokenizer()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"pinned tokenizer snapshot not available offline: {type(e).__name__}")


def test_upstream_formats_give_the_same_partner_map():
    _upstream_model_module()
    from models.loco.prompts import FORMATS, FALSETRUE

    m = RD.partner_map()
    assert {k: m[k] for k in RD.partner_map(FORMATS_0_3)} == RD.partner_map(FORMATS_0_3)
    assert m[FALSETRUE[1]] == FALSETRUE[0] and m[FALSETRUE[0]] == FALSETRUE[1]
    assert set(m) == {w for f in FORMATS for w in (f["label"], f["negative"])}


@pytest.mark.parametrize("side", ["right", "left"])
def test_gathered_ids_equal_v5_and_f2(llama_tokenizer, side):
    from src.diagnostics import common as C

    tok = llama_tokenizer
    tok.padding_side = side
    try:
        for k, (aff, neg) in V5_IDS.items():
            fmt = FORMATS_0_3[k]
            got = RD.first_label_ids(tok, [fmt["label"], fmt["negative"]], "cpu").tolist()
            assert got == [aff, neg]
            # the id F2 gathers for the label: target_ids[:, 1:][:, 0] of the same tokenization
            f2_ids = tok([fmt["label"]] * 3, padding=True, return_tensors="pt").input_ids[:, 1:][:, 0].tolist()
            assert f2_ids == [aff] * 3
            assert C.label_ids(tok, k) == {"label": aff, "negative": neg}
    finally:
        tok.padding_side = "right"


def test_install_over_f2_and_back():
    M = _upstream_model_module()
    F2.uninstall()
    RD.uninstall()
    upstream_fn = M.gpt_get_target_probs
    try:
        with pytest.raises(RuntimeError):
            RD.install("renormalized")  # F2 not bound
        assert RD.install("published") == {"readout": "published", "bound_function": "models.loco.model.gpt_get_target_probs",
                                           "installed": False}
        F2.install()
        info = RD.install("published")
        assert M.gpt_get_target_probs is F2.masked_target_probs and info["installed"] is False
        info = RD.install("renormalized")
        assert M.gpt_get_target_probs is RD.renormalized_target_probs
        assert M.QA._QA__decoder_get_formula_beliefs.__globals__["gpt_get_target_probs"] is RD.renormalized_target_probs
        assert info["replaced_function"] == "src.fixes.f2_masked_readout.masked_target_probs"
        assert RD.install("renormalized")["replaced_function"] == info["replaced_function"]  # idempotent
        RD.uninstall()
        assert M.gpt_get_target_probs is F2.masked_target_probs
    finally:
        RD.uninstall()
        F2.uninstall()
    assert M.gpt_get_target_probs is upstream_fn


def test_install_records_the_label_ids(llama_tokenizer):
    _upstream_model_module()
    info = RD.install("published", llama_tokenizer)
    assert {int(k): tuple(v.values()) for k, v in info["label_ids_formats_0_to_3"].items()} == V5_IDS
