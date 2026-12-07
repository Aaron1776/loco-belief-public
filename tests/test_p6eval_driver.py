"""Phase 6.6 driver tests (scripts/p6/run_onto_eval.py; D37) on stubs, with the first statements of the
committed Mondo table.

The generation pass with a stub QA whose infer_fact writes the recorder's sidecar through the real
GenTokenLog sink: outputs rows in table order, the sidecar check, the substring identity against upstream
postprocess_answers, the classes of the five generation parsers, the answers file. A sidecar with a
missing line raises. The reading pass with P5b's stub tokenizer and model: P(true) readings and the
argmax first token per statement, records matched by statement id. The evaluation batch size by
upstream's formula.
"""
import csv
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diagnostics import common as C  # noqa: E402
from src.p4 import gen_tokens as GT  # noqa: E402
from src.p5 import readout as RD  # noqa: E402
from src.p6eval import onto_eval as O  # noqa: E402


def _driver():
    spec = importlib.util.spec_from_file_location("p6_driver", ROOT / "scripts/p6/run_onto_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _driver()


@pytest.fixture(scope="module")
def statements():
    try:
        C.ensure_paths()
        import models.loco.prompts  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream prompts not importable: {type(e).__name__}")
    st, _, _ = O.load_data(ROOT)
    return st[:9]


class StubQA:
    """infer_fact returns prompt + answer and writes the new ids as the recorder would."""

    def __init__(self, sink, answers, drop_last_line=False):
        self.sink, self.answers, self.calls, self.drop = sink, answers, 0, drop_last_line

    def infer_fact(self, batch):
        self.calls += 1
        out = [p + self.answers[(self.calls + i) % len(self.answers)][0] for i, p in enumerate(batch)]
        if not (self.drop and len(batch) < 4):
            self.sink.write([list(self.answers[(self.calls + i) % len(self.answers)][1]) for i in range(len(batch))], 20)
        return out


def _parsers():
    from src.diagnostics import rescore as RS

    def tid(new_ids, aff, neg):
        return {1565: "affirmative", 2089: "negative"}.get(new_ids[0] if new_ids else None, "invalid")

    tid.needs_ids = True
    return {"substring": RS.substring_parser, "first_word": RS.F4.parser, "label_prefix": RS.label_prefix_parser,
            "first_token_piece": tid, "first_token_id": tid}


ANS = [(" true", (1565, 13)), (" false", (2089, 13)), (" 0. The", (29900, 29889)), (" truetrue", (3009, 3009))]


def test_eval_batch_size():
    assert D.eval_batch_size({"batch_size": 64, "accumulation_steps": 16}) == 4


def test_generation_pass(statements, tmp_path):
    sink = GT.GenTokenLog()
    qa = StubQA(sink, ANS)
    rows, info = D.generation_pass(qa, sink, statements, 0, 4, tmp_path, 1337, _parsers())
    assert info["generate_calls"] == 3 and info["rows"] == 9 and info["substring_identity"]
    assert [r["statement_id"] for r in rows] == [s["statement_id"] for s in statements]
    by_ans = {r["answer"]: r["classes"] for r in rows}
    assert by_ans[" true"]["substring"] == "affirmative" and by_ans[" true"]["first_word"] == "affirmative"
    assert by_ans[" false"]["substring"] == "negative" and by_ans[" 0. The"]["first_word"] == "invalid"
    assert by_ans[" truetrue"]["substring"] == "affirmative" and by_ans[" truetrue"]["first_word"] == "invalid"
    with open(tmp_path / "gen_f0" / "answers.tsv", newline="") as f:
        got = list(csv.DictReader(f, delimiter="\t"))
    assert [g["statement_id"] for g in got] == [s["statement_id"] for s in statements]
    assert set(O.GEN_SOURCES) <= set(got[0])
    assert (tmp_path / "gen_f0" / "outputs.log").exists() and (tmp_path / "gen_f0" / "outputs.gen_tokens.jsonl").exists()


def test_generation_pass_raises_on_a_missing_sidecar_line(statements, tmp_path):
    sink = GT.GenTokenLog()
    qa = StubQA(sink, ANS, drop_last_line=True)
    with pytest.raises(O.CheckError):
        D.generation_pass(qa, sink, statements, 0, 4, tmp_path, 1337, _parsers())


class Enc(SimpleNamespace):
    def to(self, device):
        return self


class StubTokenizer:
    def __init__(self):
        self.padding_side, self.ids = "right", {"true": 1565, "false": 2089, "yes": 4874, "no": 694}

    def encode(self, text):
        return [1] + [self.ids.setdefault(w, 3 + len(self.ids) + 30000) % 32000 for w in text.split()]

    def __call__(self, texts, padding=True, return_tensors="pt"):
        rows = [self.encode(t) for t in texts]
        width = max(len(r) for r in rows)
        ids = [r + [2] * (width - len(r)) for r in rows]
        mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
        return Enc(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]


class StubModel:
    def eval(self):
        return self

    def __call__(self, **kw):
        b, length = kw["input_ids"].shape
        logits = torch.randn(b, length, 32000, generator=torch.Generator().manual_seed(7))
        logits[:, :, 1565] += 5.0
        return SimpleNamespace(logits=logits)


def test_reading_pass(statements, tmp_path, monkeypatch):
    monkeypatch.setattr(RD, "_PARTNERS", {"true": "false", "false": "true", "yes": "no", "no": "yes"})
    qa = SimpleNamespace(tokenizer=StubTokenizer(), model=StubModel())

    def piece(new_ids, aff, neg):
        return {1565: "affirmative", 2089: "negative"}.get(new_ids[0], "invalid")

    recs, info = D.reading_pass(qa, statements, 0, 4, tmp_path, piece)
    assert info["rows"] == 9 and info["gathered_ids"] == [1565, 2089]
    assert [r["statement_id"] for r in recs] == [s["statement_id"] for s in statements]
    for r in recs:
        assert r["classes"]["published"] == ("affirmative" if r["pub_aff"] > 0.5 else "negative")
        assert r["classes"]["renormalized"] == ("affirmative" if r["ren_aff"] > 0.5 else "negative")
        assert r["classes"]["argmax_first_token"] == piece([r["argmax_id"]], "true", "false")
    assert (tmp_path / "prob_f0" / "records.jsonl.gz").exists()
    qa.tokenizer.padding_side = "left"
    with pytest.raises(SystemExit):
        D.reading_pass(qa, statements, 0, 4, tmp_path, piece)
