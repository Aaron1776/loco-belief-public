"""Phase 5 always-true baseline (scripts/p5/always_true.py; D30). CPU, no model.

The synthetic outputs rows are classed affirmative for every fact and negated fact under the
substring scorer, F4 and label_prefix in every zero-shot format (invalid 0), through the same
beliefs_from_rows the re-scoring of checkpoints uses. Needs the upstream prompts module.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diagnostics import rescore as RS  # noqa: E402


def _module():
    spec = importlib.util.spec_from_file_location("p5_always_true", ROOT / "scripts/p5/always_true.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_every_row_is_affirmative_under_each_parser(k):
    sys.path.insert(0, str(ROOT / "third_party" / "loco-llm"))
    try:
        from models.loco.prompts import FORMATS
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream prompts not importable: {type(e).__name__}")
    AT = _module()
    samples = [{"subject": f"s{i}", "predicate": f"p{i}", "fact": f"a thing {i} is a bird.", "negated_fact": f"a thing {i} is not a bird.",
                "belief": i % 2} for i in range(7)]
    rows = AT.synthetic_rows(samples, FORMATS[k])
    for name, parser in RS.default_parsers().items():
        if name not in AT.PARSERS:
            continue
        out, counts = RS.beliefs_from_rows(rows, samples, FORMATS[k], parser)
        assert out["beliefs"] == [1] * 7 and out["negated_beliefs"] == [1] * 7
        assert counts["all"] == {"affirmative": 14, "negative": 0, "invalid": 0}
