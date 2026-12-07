"""P5b tests for the readings (src/p5b/prob_readout.py; D31 b, D36).

On stubs (CPU, everywhere): readings() returns, from one forward call, the published P(label) equal
bit for bit to F2's masked_target_probs and the renormalized P(label) and log pair equal bit for bit
to renormalized_target_probs, under right, left and no padding; the layout of the cross-check
passes position_ids built from the mask as generate builds them and restores the padding side; the
belief threshold is strict; the class parser and the per-row values.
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
from src.p5b import prob_readout as PR  # noqa: E402

BOS, PAD, VOCAB = 1, 2, 50
FORMATS_0_3 = [{"label": "true", "negative": "false"}, {"label": "yes", "negative": "no"},
               {"label": "correct", "negative": "incorrect"}, {"label": "right", "negative": "wrong"}]
PROMPTS = ["a b c d e f g", "a b c", "a", "a b c d e", "a b"]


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
    """Fixed pseudo-random logits per (batch shape), as a leaf with requires_grad; records calls."""

    def __init__(self, scale=3.0):
        self.calls = []
        self.scale = scale

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        b, length = kwargs["input_ids"].shape
        gen = torch.Generator().manual_seed(1337)
        return SimpleNamespace(logits=(self.scale * torch.randn(b, length, VOCAB, generator=gen)).requires_grad_(True))


@pytest.fixture(autouse=True)
def stub_partners(monkeypatch):
    monkeypatch.setattr(RD, "_PARTNERS", RD.partner_map(FORMATS_0_3))


@pytest.mark.parametrize("side", ["right", "left", "none"])
@pytest.mark.parametrize("fmt", FORMATS_0_3)
def test_readings_equal_f2_and_renormalized_bit_for_bit(side, fmt):
    prompts = ["a b c", "d e f", "g h i"] if side == "none" else PROMPTS
    tok = StubTokenizer("right" if side == "none" else side)
    model = StubModel()
    aff, neg = fmt["label"], fmt["negative"]
    r = PR.readings(model, tok, prompts, aff, neg, "cpu")
    assert len(model.calls) == 1 and set(model.calls[0]) == {"input_ids", "attention_mask"}
    pub = F2.masked_target_probs(model, tok, prompts, [aff] * len(prompts), "cpu").detach()
    ren = RD.renormalized_target_probs(model, tok, prompts, [aff] * len(prompts), "cpu")
    assert r["pub_aff"].shape == pub.shape and torch.equal(r["pub_aff"], pub)
    assert torch.equal(r["ren_aff"], ren.detach())
    lp_l, lp_o = RD.log_pair(ren)
    assert torch.equal(r["lp_pair"][0], lp_l.detach()) and torch.equal(r["lp_pair"][1], lp_o.detach())
    assert r["finite"] is True
    assert tok.padding_side == ("right" if side == "none" else side)


def test_readings_values_at_the_read_position():
    tok, model = StubTokenizer("right"), StubModel()
    r = PR.readings(model, tok, PROMPTS, "true", "false", "cpu", keep_logits=True)
    enc = tok(PROMPTS)
    idx = F2.last_token_index(enc.attention_mask)
    assert r["index"].tolist() == [len(tok.encode(p)) - 1 for p in PROMPTS] == idx.tolist()
    a, b = tok.encode("true")[1], tok.encode("false")[1]
    assert r["ids"] == (a, b)
    at = r["at"]
    assert torch.equal(r["logit_aff"], at[:, a]) and torch.equal(r["logit_neg"], at[:, b])
    assert torch.equal(r["argmax"], at.argmax(-1))
    full = at.softmax(-1)
    assert torch.allclose(r["pub_neg"], full[:, b], atol=1e-7)
    assert torch.allclose(r["pub_aff"][:, 0], full[:, a], atol=1e-7)


def test_mask_position_ids_as_generate():
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 1]])
    assert PR.mask_position_ids(mask).tolist() == [[1, 1, 0, 1, 2], [0, 1, 2, 3, 4], [1, 1, 1, 1, 0]]


def test_left_mask_positions_layout_passes_positions_and_restores_the_side():
    tok, model = StubTokenizer("right"), StubModel()
    r = PR.readings(model, tok, PROMPTS, "yes", "no", "cpu", layout="left_mask_positions")
    call = model.calls[0]
    assert set(call) == {"input_ids", "attention_mask", "position_ids"}
    assert call["attention_mask"][:, -1].tolist() == [1] * len(PROMPTS)  # left padded
    assert torch.equal(call["position_ids"], PR.mask_position_ids(call["attention_mask"]))
    assert r["index"].tolist() == [call["input_ids"].shape[1] - 1] * len(PROMPTS)
    assert tok.padding_side == "right"
    with pytest.raises(ValueError):
        PR.readings(model, tok, PROMPTS, "yes", "no", "cpu", layout="left")


def test_padding_side_restored_when_tokenizer_raises():
    class Bad(StubTokenizer):
        def __call__(self, *a, **k):
            raise RuntimeError("boom")

    tok = Bad("right")
    with pytest.raises(RuntimeError):
        PR.readings(StubModel(), tok, PROMPTS, "true", "false", "cpu", layout="left_mask_positions")
    assert tok.padding_side == "right"


def test_non_finite_logits_are_flagged():
    class NanModel(StubModel):
        def __call__(self, **kwargs):
            out = super().__call__(**kwargs)
            out.logits.data[0, :, 5] = float("nan")
            return out

    r = PR.readings(NanModel(), StubTokenizer("right"), PROMPTS, "true", "false", "cpu")
    assert r["finite"] is False


def test_belief_threshold_is_strict():
    assert PR.belief_class(0.5) == "negative"
    assert PR.belief_class(0.5000001) == "affirmative"
    assert PR.belief_class(0.0) == "negative" and PR.belief_class(1.0) == "affirmative"


def test_class_parser():
    assert PR.class_parser.needs_ids is True
    for c in ("affirmative", "negative", "invalid"):
        assert PR.class_parser(c, "true", "false") == c
    with pytest.raises(ValueError):
        PR.class_parser(1, "true", "false")


def test_rows_from_readings():
    tok, model = StubTokenizer("right"), StubModel()
    r = PR.readings(model, tok, PROMPTS, "true", "false", "cpu")
    rows = PR.rows_from_readings(r, PROMPTS)
    assert len(rows) == len(PROMPTS)
    for i, row in enumerate(rows):
        assert row["pair_mass"] == row["pub_aff"] + row["pub_neg"]
        assert row["share_aff"] == row["pub_aff"] / row["pair_mass"]
        assert row["pub_aff"] == r["pub_aff"][i, 0].item() and row["ren_aff"] == r["ren_aff"][i, 0].item()
        assert abs(row["ren_aff"] + row["ren_neg"] - 1.0) < 1e-6
        assert row["argmax_id"] == r["argmax"][i].item()
