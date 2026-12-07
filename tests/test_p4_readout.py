"""Phase 4 tests for F2 (plan section 8): the readout index points at the last non-padding token
for every sequence in a mixed-length batch, the attention mask reaches the forward pass, and the
published readout (softmax over the full vocabulary, first token of the label) is otherwise kept.

(a), (b) and (d) run on CPU with stubs. (c) and the comparison with the upstream function need
transformers, the upstream package and the cached tokenizer, so they run in the container through
scripts/upstream_env.sh and are skipped elsewhere.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fixes import f2_masked_readout as F2  # noqa: E402

BOS, PAD, VOCAB = 1, 2, 50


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
    """Returns fixed pseudo-random logits per (row, position); records the forward arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        b, length = kwargs["input_ids"].shape
        gen = torch.Generator().manual_seed(1337)
        return SimpleNamespace(logits=torch.randn(b, length, VOCAB, generator=gen))


PROMPTS = ["a b c d e f g", "a b c", "a", "a b c d e", "a b"]  # real lengths 8, 4, 2, 6, 3 with BOS


# ---- (a) index from the mask ----------------------------------------------------------------------

def test_last_token_index_right_left_and_unpadded():
    right = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    left = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1]])
    assert F2.last_token_index(right).tolist() == [4, 2, 0]
    assert F2.last_token_index(left).tolist() == [4, 4, 4]
    assert F2.last_token_index(torch.ones(3, 7, dtype=torch.long)).tolist() == [6, 6, 6]


@pytest.mark.parametrize("side", ["right", "left"])
def test_last_token_index_on_a_mixed_length_batch(side):
    tok = StubTokenizer(side)
    enc = tok(PROMPTS)
    idx = F2.last_token_index(enc.attention_mask)
    for row, prompt in enumerate(PROMPTS):
        own = tok.encode(prompt)
        i = int(idx[row])
        assert int(enc.input_ids[row, i]) == own[-1] and int(enc.attention_mask[row, i]) == 1
        if side == "right":
            assert i == len(own) - 1 and enc.input_ids[row, : i + 1].tolist() == own
            assert (enc.input_ids[row, i + 1:] == PAD).all()
        else:
            assert i == enc.input_ids.shape[1] - 1 and enc.input_ids[row, -len(own):].tolist() == own


def test_last_token_index_rejects_bad_masks():
    with pytest.raises(ValueError):
        F2.last_token_index(torch.tensor([[1, 0, 1, 0]]))  # real tokens not contiguous
    with pytest.raises(ValueError):
        F2.last_token_index(torch.tensor([[0, 0, 0]]))  # no real token
    with pytest.raises(ValueError):
        F2.last_token_index(torch.tensor([1, 1, 0]))  # not (batch, length)


# ---- (b) the readout function on stubs ------------------------------------------------------------

@pytest.mark.parametrize("side", ["right", "left"])
def test_masked_readout_reads_the_last_real_position_and_passes_the_mask(side):
    tok, model = StubTokenizer(side), StubModel()
    targets = ["true"] * len(PROMPTS)
    out = F2.masked_target_probs(model=model, tokenizer=tok, inputs=PROMPTS, targets=targets, gpu_id="cpu")
    enc = tok(PROMPTS)
    assert len(model.calls) == 1
    assert torch.equal(model.calls[0]["attention_mask"], enc.attention_mask)
    assert torch.equal(model.calls[0]["input_ids"], enc.input_ids)
    label_tok = tok.encode("true")[1]  # first token after BOS of the label tokenized alone (plan C1)
    probs = model(input_ids=enc.input_ids).logits.softmax(-1)  # softmax over the full vocabulary
    assert out.shape == (len(PROMPTS), 1)
    for row, prompt in enumerate(PROMPTS):
        true_last = (len(tok.encode(prompt)) - 1) if side == "right" else enc.input_ids.shape[1] - 1
        assert out[row, 0].item() == probs[row, true_last, label_tok].item()
    if side == "right":  # position -1, the released readout, is a padding position for every padded row
        released = probs[:, -1, label_tok]
        padded = [r for r, p in enumerate(PROMPTS) if len(tok.encode(p)) < enc.input_ids.shape[1]]
        assert len(padded) == 4 and all(out[r, 0].item() != released[r].item() for r in padded)


def test_masked_readout_equals_position_minus_one_without_padding():
    tok, model = StubTokenizer("right"), StubModel()
    prompts = ["a b c", "d e f", "g h i"]
    out = F2.masked_target_probs(model, tok, prompts, ["yes"] * 3, "cpu")
    enc = tok(prompts)
    probs = model(input_ids=enc.input_ids).logits.softmax(-1)
    assert torch.equal(out[:, 0], probs[:, -1, tok.encode("yes")[1]])


def _upstream_model_module():
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    try:
        import models.loco.model as M
    except Exception as e:  # noqa: BLE001  (upstream not on PYTHONPATH, or a missing dependency)
        pytest.skip(f"upstream models.loco.model not importable here: {type(e).__name__}")
    return M


def test_equals_upstream_function_on_an_unpadded_batch():
    M = _upstream_model_module()
    F2.uninstall()
    tok = StubTokenizer("right")
    prompts = ["a b c", "d e f", "g h i", "j k l"]
    up = M.gpt_get_target_probs(model=StubModel(), tokenizer=tok, inputs=prompts, targets=["true"] * 4, gpu_id="cpu")
    ours = F2.masked_target_probs(model=StubModel(), tokenizer=tok, inputs=prompts, targets=["true"] * 4, gpu_id="cpu")
    assert torch.equal(up, ours)


# ---- (c) real tokenizer, real training prompts (container) ----------------------------------------

@pytest.fixture(scope="module")
def llama_tokenizer():
    pytest.importorskip("transformers")
    from src.diagnostics import common as C

    try:
        return C.load_tokenizer()  # pad = eos, right padding, as upstream's quantized path (C9)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"pinned tokenizer snapshot not available offline: {type(e).__name__}")


@pytest.fixture(scope="module")
def training_prompt_batches():
    from src.diagnostics import common as C

    try:
        _, batches = C.constraint_batches()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream data not available (run through scripts/upstream_env.sh): {type(e).__name__}")
    out = []
    for batch in batches[:3]:
        for name in C.PROMPT_LISTS:
            for fmt in C.TRAIN_FORMATS:
                out.append(C.format_prompts(batch[name], fmt))
    return out


@pytest.mark.parametrize("side", ["right", "left"])
def test_index_on_real_training_batches(llama_tokenizer, training_prompt_batches, side):
    tok = llama_tokenizer
    tok.padding_side = side
    try:
        n_rows = n_padded = 0
        for prompts in training_prompt_batches:
            enc = tok(prompts, padding=True, return_tensors="pt")
            idx = F2.last_token_index(enc.attention_mask)
            width = enc.input_ids.shape[1]
            for row, prompt in enumerate(prompts):
                own = tok(prompt).input_ids  # unpadded encoding of this prompt alone
                i = int(idx[row])
                n_rows += 1
                n_padded += int(len(own) < width)
                if side == "right":
                    assert i == len(own) - 1
                    assert enc.input_ids[row, : i + 1].tolist() == own
                    assert (enc.input_ids[row, i + 1:] == tok.pad_token_id).all()
                    assert int(enc.attention_mask[row, i + 1:].sum()) == 0
                else:
                    assert i == width - 1
                    assert enc.input_ids[row, width - len(own):].tolist() == own
                    assert (enc.input_ids[row, : width - len(own)] == tok.pad_token_id).all()
        assert n_rows == 3 * 4 * 2 * 64 and n_padded > 0.9 * n_rows  # mixed lengths: most rows are padded (V6)
    finally:
        tok.padding_side = "right"


# ---- (d) installation -----------------------------------------------------------------------------

def test_install_rebinds_the_module_function_and_uninstall_restores_it():
    M = _upstream_model_module()
    F2.uninstall()
    upstream_fn = M.gpt_get_target_probs
    assert upstream_fn is not F2.masked_target_probs and upstream_fn.__module__ == "models.loco.model"
    try:
        info = F2.install()
        assert M.gpt_get_target_probs is F2.masked_target_probs
        # the QA readout methods resolve the name in the module globals at call time
        assert M.QA._QA__decoder_get_formula_beliefs.__globals__["gpt_get_target_probs"] is F2.masked_target_probs
        assert info["replaced_function"] == "models.loco.model.gpt_get_target_probs"
        assert F2.install()["replaced_function"] == "models.loco.model.gpt_get_target_probs"  # idempotent
    finally:
        F2.uninstall()
    assert M.gpt_get_target_probs is upstream_fn
