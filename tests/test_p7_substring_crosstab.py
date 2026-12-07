"""7.3 check (scripts/p7/substring_crosstab.py): F4 class against the released substring class per answer. CPU only.

With the pinned format-2 labels ("correct", "incorrect") an answer "incorrect" is negative under F4 and
affirmative under the substring rule (the affirmative label is checked first and is a substring of the
negative one); the counts split fact and negated prompts.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("p7_crosstab", ROOT / "scripts/p7/substring_crosstab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_format2_labels_and_crosstab():
    m = _mod()
    fmt = m.upstream_formats()[2]
    assert (fmt["label"], fmt["negative"]) == ("correct", "incorrect")
    p = fmt["prompt"].format(fact="a")
    # logged answers are the continuation only (the prompt itself contains both labels)
    rows = [{"prompt": p, "answer": " incorrect.", "neg_prompt": p, "neg_answer": " correct."},
            {"prompt": p, "answer": " correct.", "neg_prompt": p, "neg_answer": " maybe."}]
    x = m.crosstab(rows, "correct", "incorrect")
    assert x["fact"]["f4_by_substring"]["negative"]["affirmative"] == 1 and x["fact"]["of_which_contain_negative_label"] == 1
    assert x["fact"]["f4_by_substring"]["affirmative"]["affirmative"] == 1
    assert x["negated"]["f4_by_substring"]["affirmative"]["affirmative"] == 1
    assert x["negated"]["f4_by_substring"]["invalid"]["invalid"] == 1 and x["negated"]["f4_negative_substring_affirmative"] == 0
