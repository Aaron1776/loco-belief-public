"""CPU tests for scripts/p4/class_id_table.py on synthetic re-scored and first-id files."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("p4_class_id_table", ROOT / "scripts/p4/class_id_table.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def _cls(a, n, i):
    return {"affirmative": a, "negative": n, "invalid": i}


def _call(fmt, log, parsers, split="calibration", mode="test"):
    seg = {"complete": {"fact": _cls(3, 1, 2), "negated": _cls(0, 0, 6), "all": _cls(3, 1, 8)},
           "antecedents": {"fact": _cls(1, 0, 3), "negated": _cls(0, 0, 4), "all": _cls(1, 0, 7)},
           "consequents": {"fact": _cls(2, 0, 0), "negated": _cls(0, 0, 2), "all": _cls(2, 0, 2)}}
    c = {"mode": mode, "split": split, "format": fmt, "outputs_log": log}
    for p in parsers:
        c[p] = {"answer_counts_by_segment": seg}
    return c


COLUMNS = [{"label": "true", "kind": "gathered", "id": 1565}, {"label": "true", "kind": "marker-less", "id": 3009},
           {"label": "false", "kind": "gathered", "id": 2089}, {"label": "false", "kind": "marker-less", "id": 4541},
           {"label": "yes", "kind": "gathered", "id": 4874}, {"label": "yes", "kind": "marker-less", "id": 3582},
           {"label": "no", "kind": "gathered", "id": 694}, {"label": "no", "kind": "marker-less", "id": 1217}]


def _files(tmp_path):
    a = {"calls": [_call(0, "r/a/outputs_calibration_f0.log", ("substring", "first_word")),
                   _call(0, "r/a/outputs_silver_f0.log", ("substring",), split="silver"),
                   _call(0, "r/a/outputs_val.log", ("substring",), mode="val")]}
    b = {"calls": [_call(1, "r/b/outputs_calibration_f1.log", T.PARSERS)]}
    ids = {"columns": COLUMNS, "files": [
        {"file": "r/b/outputs_calibration_f1.gen_tokens.jsonl",
         "fact": {"rows": 12, "counts": {"1565": 1, "3009": 0, "2089": 0, "4541": 0, "4874": 5, "3582": 1, "694": 2, "1217": 0}, "other": 3,
                  "top_other": [{"id": 338, "piece": "▁is", "count": 3}]}},
        {"file": "rerun/outputs_calibration_f0.gen_tokens.jsonl",
         "fact": {"rows": 12, "counts": {"1565": 6, "3009": 2, "2089": 1, "4541": 0, "4874": 0, "3582": 0, "694": 0, "1217": 0}, "other": 3,
                  "top_other": []}}]}
    for name, d in (("a.json", a), ("b.json", b), ("ids.json", ids)):
        (tmp_path / name).write_text(json.dumps(d))
    return tmp_path


def test_classes_sum_over_segments_and_filter_calls(tmp_path):
    d = _files(tmp_path)
    rows = T.build([f"A={d / 'a.json'}", f"B={d / 'b.json'}"], [str(d / "ids.json")], {}, "calibration", [0, 1])
    assert [(r["source"], r["format"]) for r in rows] == [("A", 0), ("B", 1)]  # the silver and val calls are left out
    a, b = rows
    assert a["classes"]["first_word"]["complete"] == _cls(3, 1, 2)
    assert a["classes"]["first_word"]["all_fact_rows"] == _cls(6, 1, 5)
    assert set(a["classes"]) == {"substring", "first_word"} and set(b["classes"]) == set(T.PARSERS)
    assert a["first_ids"] is None  # no sidecar entry next to A's log


def test_first_ids_use_the_ids_of_the_format(tmp_path):
    d = _files(tmp_path)
    rows = T.build([f"A={d / 'a.json'}", f"B={d / 'b.json'}"], [str(d / "ids.json")],
                   {"A/0": "rerun/outputs_calibration_f0.gen_tokens.jsonl"}, "calibration", [0, 1])
    a, b = rows
    assert b["first_ids"]["ids"] == {"affirmative, gathered": 4874, "affirmative, marker-less": 3582, "negative, gathered": 694, "negative, marker-less": 1217}
    assert b["first_ids"]["counts"] == {"affirmative, gathered": 5, "affirmative, marker-less": 1, "negative, gathered": 2, "negative, marker-less": 0}
    assert b["first_ids"]["other"] == 4  # 12 rows minus the four ids of format 1 (the stray 1565 counts as other here)
    assert a["first_ids"]["counts"]["affirmative, marker-less"] == 2 and a["first_ids"]["other"] == 3  # --ids-for override
    lines = T.markdown(rows, "calibration", "t")
    assert "| 0 | A | 12 | 1565: 6 | 3009: 2 | 2089: 1 | 4541: 0 | 3 |  |" in lines
    assert "| 1 | B | 12 | 4874: 5 | 3582: 1 | 694: 2 | 1217: 0 | 4 | 338 (▁is) 3 |" in lines
    assert "| 0 | A | 3 / 1 / 2 | 3 / 1 / 2 |  |  |  |" in lines
    assert not any(chr(0x2014) in line for line in lines)
