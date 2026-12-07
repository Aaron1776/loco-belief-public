"""CPU tests for src/diagnostics/eval_outputs.py (V10, V8, V9 output parsing). No model needed."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diagnostics import eval_outputs as EO  # noqa: E402


def line(p, a, l, np_, na, nl):
    # exactly how upstream trainer.py L319 writes a line: f"{tuple}\n"
    return f"{(p, a, l, np_, na, nl)}\n"


def test_parse_log_line_roundtrip_with_newlines_and_quotes():
    s = line('Fact: x Answer: ', ' 1. "true"\nYou', 1, "Fact: not x Answer: ", "sierp", 0)
    r = EO.parse_log_line(s)
    assert r["answer"] == ' 1. "true"\nYou' and r["label"] == 1 and r["neg_answer"] == "sierp" and r["neg_label"] == 0


def test_parse_log_line_rejects_wrong_arity():
    with pytest.raises(ValueError):
        EO.parse_log_line("('a', 'b')")


def test_classify_substring_vs_word():
    # "incorrect" contains "correct": substring says both, word says negative only
    assert EO.classify(" incorrect", "correct", "incorrect", "substring") == "both"
    assert EO.classify(" incorrect", "correct", "incorrect", "word") == "neg_only"
    assert EO.classify(" untrue", "true", "false", "substring") == "aff_only"
    assert EO.classify(" untrue", "true", "false", "word") == "neither"
    assert EO.classify(" True.", "true", "false") == "aff_only"
    assert EO.classify(" true or false", "true", "false") == "both"
    assert EO.classify(" sierp", "true", "false") == "neither"
    assert EO.classify("", "yes", "no") == "neither"
    assert EO.classify(" nope", "yes", "no", "substring") == "neg_only"
    assert EO.classify(" nope", "yes", "no", "word") == "neither"


def test_segment_and_sizes():
    rows = list(range(10))
    s = EO.segment(rows, [("complete", 5), ("antecedents", 3), ("consequents", 2)])
    assert s["complete"] == [0, 1, 2, 3, 4] and s["antecedents"] == [5, 6, 7] and s["consequents"] == [8, 9]
    with pytest.raises(ValueError):
        EO.segment(rows, [("complete", 5)])


def fake_masks(prompts):
    # pad to the longest prompt by character count; right or left side does not matter here
    n = max(len(p) for p in prompts)
    return [[1] * len(p) + [0] * (n - len(p)) for p in prompts]


def test_padded_flags_uses_consecutive_batches():
    prompts = ["aa", "a", "bbb", "bbb", "c"]
    # batches of 2: ["aa","a"] -> a padded; ["bbb","bbb"] -> none; ["c"] -> none
    assert EO.padded_flags(prompts, 2, fake_masks) == [False, True, False, False, False]
    assert EO.padded_flags(prompts, 5, fake_masks) == [True, True, False, False, True]


def test_summarize_segment_counts_and_padding():
    text = "".join([
        line("P1", " true", 1, "N1", " false", 0),
        line("P2", " sierp", 0, "N2", " 1. true", 1),
        line("P3", " sierp", 0, "N3", " untrue", 1),
    ])
    rows = [EO.parse_log_line(x) for x in text.splitlines()]
    s = EO.summarize_segment(rows, "true", "false", [False, True, True], [False, False, True])
    assert s["n_answers"] == 6 and s["label_mismatches"] == 0
    assert s["classes_substring"]["all"] == {"aff_only": 3, "neg_only": 1, "both": 0, "neither": 2}
    assert s["neither_fraction_substring"] == pytest.approx(2 / 6)
    assert s["classes_word"]["all"]["neither"] == 3  # "untrue" is not the word "true"
    assert s["affirmative_scored"] == {"fact": 1, "negated": 2}
    assert s["top_answers"][0] == [repr(" sierp"), 2]
    assert s["by_padding"]["padded"]["n"] == 3 and s["by_padding"]["padded"]["neither"] == 2
    assert s["by_padding"]["unpadded"]["neither"] == 0
    assert s["padded_fraction"] == pytest.approx(0.5)


def test_label_check_detects_mismatch():
    rows = [EO.parse_log_line(line("P", " true", 0, "N", " no", 0))]
    assert EO.label_check(rows, "true") == 1
