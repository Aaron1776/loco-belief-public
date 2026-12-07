"""CPU checks of the paper rows typed for Phase 3 (configs/p3/paper_tables_6_17_llama2_7b.json)."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = json.loads((REPO / "configs/p3/paper_tables_6_17_llama2_7b.json").read_text())
V10 = json.loads((REPO / "configs/v10/paper_llama2_7b_zeroshot.json").read_text())
SIX = ["FAC", "IMP", "REV", "NEG", "SELF_IMP", "SELF_REV"]


def test_every_cell_has_the_four_rows_and_a_table():
    assert sorted(DOC["beliefbank"]) == sorted(f"{s}/format{k}" for s in ("calibration", "silver") for k in range(4))
    for cell, v in DOC["beliefbank"].items():
        assert v["table"].startswith("Table ") and isinstance(v["page"], int)
        assert set(v["rows"]) == {"ZERO_SHOT", "NEG", "F-IMP", "SUPER"}
        for r in v["rows"].values():
            assert all(0.0 <= r[c] <= 1.0 for c in SIX + ["AVG"]) and r["PPL"] > 1


def test_avg_is_the_rounded_mean_of_six_or_a_documented_exception():
    exc = DOC["avg_check"]["exceptions_in_the_paper"]
    seen = set()
    for cell, v in DOC["beliefbank"].items():
        for name, r in v["rows"].items():
            m = round(sum(r[c] for c in SIX) / 6, 4)
            assert r["AVG_recomputed_from_rounded"] == m
            key = f"{v['table']} {name}"
            if abs(m - r["AVG"]) <= 0.0051:
                assert key not in exc
            else:
                assert key in exc and exc[key]["mean_of_six"] == m and exc[key]["printed_AVG"] == r["AVG"]
                seen.add(key)
    assert seen == set(exc)


def test_zero_shot_rows_equal_the_v10_config():
    for cell, v in DOC["beliefbank"].items():
        a, b = v["rows"]["ZERO_SHOT"], V10["rows"][cell]
        assert v["table"] == b["table"] and v["page"] == b["page"]
        assert all(a[c] == b[c] for c in SIX + ["AVG", "PPL"])


def test_loco_rows_share_one_ppl_per_variant():
    for name, ppl in (("NEG", 62.21), ("F-IMP", 67.15), ("SUPER", 62.23)):
        assert all(v["rows"][name]["PPL"] == ppl for v in DOC["beliefbank"].values())


def test_table17_rows_sum_to_2635():
    for name, r in DOC["entailmentbank_table17"]["rows"].items():
        assert r["yes"] + r["no"] + r["invalid_yesno"] == 2635, name
        assert r["true"] + r["false"] + r["invalid_truefalse"] == 2635, name
    assert set(DOC["entailmentbank_table17"]["rows"]) == {"LLaMA-2-7B", "NEG", "F-IMP", "SUPER"}


def test_depth_tables_are_reference_only():
    d = DOC["depth_tables_no_released_code"]
    assert "C28" in d["note"]
    for t in ("Table 14", "Table 15", "Table 16"):
        for rows in d[t]["rows"].values():
            assert sorted(rows) == ["1", "2", "3", "4", "5"] and all(0 <= x <= 1 for x in rows.values())


def test_variant_mapping():
    assert DOC["variant_to_paper_row"] == {"implication": "F-IMP", "all": "SUPER", "negation": "NEG"}
