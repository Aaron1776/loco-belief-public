"""CPU tests for the generated-token observer (src/p4/gen_tokens.py, --log-gen-tokens, D27) and the
two first-generated-token parsers. Stubs only; the proof on real output is the byte-identical
rerun of a Phase 3 evaluation with the observer on (verification 4.1)."""
import gzip
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diagnostics import rescore as RS  # noqa: E402
from src.p4 import gen_tokens as GT  # noqa: E402

# the Llama-2 ids of these pieces (results/p4/checks/tokenizations.txt, pinned tokenizer)
VOCAB = {"▁true": 1565, "true": 3009, "▁false": 2089, "false": 4541, "▁yes": 4874, "yes": 3582,
         "▁no": 694, "▁True": 5852, "▁": 29871, "1": 29896, "<unk>": 0, "<s>": 1, "</s>": 2}
PIECES = {v: k for k, v in VOCAB.items()}


class StubTokenizer:
    unk_token_id = 0

    def __call__(self, texts, padding=True):
        return SimpleNamespace(input_ids=[[1, VOCAB["▁" + t]] for t in texts])  # BOS, then the word-start piece

    def convert_tokens_to_ids(self, piece):
        return VOCAB.get(piece, 0)

    def convert_ids_to_tokens(self, tid):
        return PIECES.get(tid, f"<{tid}>")


class StubModel:
    def __init__(self):
        self.calls = []

    def generate(self, *args, **kwargs):
        self.calls.append((args, dict(kwargs)))
        ids = kwargs["input_ids"]
        new = torch.tensor([[3009, 3009, 3009, 3009]] * ids.shape[0])
        return torch.cat([ids, new], dim=1)


def test_observer_returns_the_same_object_and_writes_the_new_ids(tmp_path):
    qa = SimpleNamespace(model=StubModel())
    sink = GT.GenTokenLog()
    info = GT.install(qa, sink)
    assert info["patched"].startswith("QA.model.generate") and GT.install(qa, sink).get("already_installed") is True
    sink.start(tmp_path / "outputs_calibration_f0.gen_tokens.jsonl")
    ids = torch.tensor([[1, 5, 6], [1, 7, 2]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    out = qa.model.generate(input_ids=ids, attention_mask=mask, do_sample=True, max_new_tokens=4)
    assert out.shape == (2, 7) and torch.equal(out[:, :3], ids)
    args, kwargs = qa.model.calls[0]
    assert args == () and set(kwargs) == {"input_ids", "attention_mask", "do_sample", "max_new_tokens"}  # passed through
    assert kwargs["input_ids"] is ids and len(qa.model.calls) == 1
    qa.model.generate(input_ids=ids, attention_mask=mask)  # the negated batch
    facts, negated = GT.read(sink.path)
    assert facts == [[3009] * 4] * 2 and negated == [[3009] * 4] * 2 and sink.calls == 2 and sink.errors == []


def test_observer_does_not_consume_random_numbers():
    qa = SimpleNamespace(model=StubModel())
    sink = GT.GenTokenLog()  # no path set: nothing is written
    GT.install(qa, sink)
    torch.manual_seed(1337)
    before = torch.get_rng_state().clone()
    qa.model.generate(input_ids=torch.tensor([[1, 5]]))
    assert torch.equal(torch.get_rng_state(), before)


def test_observer_never_breaks_generate(tmp_path):
    class Odd:
        def generate(self, *args, **kwargs):
            return "not a tensor"

    qa = SimpleNamespace(model=Odd())
    sink = GT.GenTokenLog()
    GT.install(qa, sink)
    sink.start(tmp_path / "x.gen_tokens.jsonl")
    assert qa.model.generate(input_ids=torch.tensor([[1]])) == "not a tensor"
    assert len(sink.errors) == 1


def test_sidecar_path_and_gzip_reading(tmp_path):
    assert GT.sidecar_path("results/p4/x/outputs_test_silver_f0.log").name == "outputs_test_silver_f0.gen_tokens.jsonl"
    p = tmp_path / "outputs_calibration_f0.gen_tokens.jsonl"
    with gzip.open(str(p) + ".gz", "wt", encoding="utf-8") as f:
        f.write('{"width": 3, "new_ids": [[1565, 2], [3009, 3009]]}\n{"width": 4, "new_ids": [[694], []]}\n')
    assert GT.resolve(p).name.endswith(".gz")
    assert GT.read(p) == ([[1565, 2], [3009, 3009]], [[694], []])
    assert GT.resolve(tmp_path / "missing.jsonl") is None


def test_label_ids_and_the_two_parsers():
    tok = StubTokenizer()
    assert GT.label_ids(tok, "true") == (1565, {1565, 3009})
    assert GT.label_ids(tok, "no") == (694, {694})  # the vocabulary stub has no marker-less "no"
    parsers = GT.make_parsers(tok)
    piece, strict = parsers["first_token_piece"], parsers["first_token_id"]
    assert piece.needs_ids and strict.needs_ids
    # marker-less 'true' first: the piece equals the label, the id is not the one the readout gathers
    assert piece([3009, 3009, 3009, 3009], "true", "false") == "affirmative"
    assert strict([3009, 3009, 3009, 3009], "true", "false") == "invalid"
    assert piece([1565, 1565], "true", "false") == strict([1565, 1565], "true", "false") == "affirmative"
    assert piece([2089], "true", "false") == strict([2089], "true", "false") == "negative"
    assert piece([4541], "true", "false") == "negative" and strict([4541], "true", "false") == "invalid"
    assert piece([5852], "true", "false") == "invalid"       # "▁True": exact piece comparison, case sensitive
    assert piece([29871, 1565], "true", "false") == "invalid"  # a lone prefix piece first
    assert piece([], "true", "false") == strict([], "true", "false") == "invalid"
    assert piece([4874, 1565], "yes", "no") == "affirmative" and piece([4874, 1565], "true", "false") == "invalid"


def test_first_id_summary(tmp_path):
    p = tmp_path / "outputs_calibration_f0.gen_tokens.jsonl"
    p.write_text('{"width": 3, "new_ids": [[3009, 3009], [3009, 2], [1565]]}\n{"width": 4, "new_ids": [[3009], [29871, 1], []]}\n')
    s = GT.first_id_summary(p, StubTokenizer(), ("true", "false"))
    assert s["n_fact_rows"] == 3 and s["n_negated_rows"] == 3
    assert s["labels"]["affirmative"] == {"label": "true", "gathered_id": 1565, "gathered_piece": "▁true", "ids_with_this_piece": [1565, 3009]}
    assert s["fact"][0] == {"id": 3009, "piece": "true", "count": 2} and s["fact"][1] == {"id": 1565, "piece": "▁true", "count": 1}
    assert {r["id"]: r["count"] for r in s["negated"]} == {3009: 1, 29871: 1, None: 1}


def test_beliefs_from_rows_with_an_id_parser():
    fmt = {"prompt": "Fact: {fact} Answer: ", "label": "true", "negative": "false"}
    samples = [{"subject": "a", "predicate": "p", "fact": "A.", "negated_fact": "Not A.", "belief": 1},
               {"subject": "a", "predicate": "q", "fact": "B.", "negated_fact": "Not B.", "belief": 0}]
    rows = [{"prompt": fmt["prompt"].format(fact=s["fact"]), "answer": "truetruetruetrue", "label": 1,
             "neg_prompt": fmt["prompt"].format(fact=s["negated_fact"]), "neg_answer": "truetruetruetrue", "neg_label": 1} for s in samples]
    parsers = RS.default_parsers(StubTokenizer(), with_ids=True)
    assert list(parsers) == ["substring", "first_word", "label_prefix", "first_token_piece", "first_token_id"]
    ids = ([[3009] * 4, [1565]], [[2089], [3009] * 4])
    b, counts = RS.beliefs_from_rows(rows, samples, fmt, parsers["first_token_piece"], ids)
    assert b["beliefs"] == [1, 1] and b["negated_beliefs"] == [0, 1]
    assert counts["all"] == {"affirmative": 3, "negative": 1, "invalid": 0}
    b, counts = RS.beliefs_from_rows(rows, samples, fmt, parsers["first_token_id"], ids)
    assert b["beliefs"] == [0, 1] and b["negated_beliefs"] == [0, 0]
    assert counts["all"] == {"affirmative": 1, "negative": 1, "invalid": 2}
    with pytest.raises(ValueError):
        RS.beliefs_from_rows(rows, samples, fmt, parsers["first_token_id"], None)
    with pytest.raises(ValueError):
        RS.beliefs_from_rows(rows, samples, fmt, parsers["first_token_id"], (ids[0][:1], ids[1]))
