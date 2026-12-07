"""CPU tests for scripts/p4/summarize.py on committed Phase 3 files (same record shapes as Phase 4)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("p4_summarize", ROOT / "scripts/p4/summarize.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

RS = "results/p4/p3_rescored"


def test_train_tables_reproduce_the_3_2_numbers():
    out, lines = S.train_summary(argparse.Namespace(runs=["results/p3/3_implication_published_f01_1337"]))
    rows = out["runs"][0]["epochs"]
    assert [r["n_batches"] for r in rows] == [198] * 5
    # verification 3.2-implication: epoch 4 mean 30.7876, median 7.0773, max 613.65; epoch 0 draws 105 / 93
    assert round(rows[4]["mean_loss"], 4) == 30.7876 and round(rows[4]["median_loss"], 4) == 7.0773 and round(rows[4]["max_loss"], 2) == 613.65
    assert rows[0]["format_draws"] == {"0": 105, "1": 93} and rows[0]["wall_s"] == 2911.0
    assert any(line.startswith("| 4 | 2,909.5 | 105 / 93 | 30.7876 | 7.0773 |") for line in lines)
    assert len(out["runs"][0]["validation"]) == 10 and len(out["runs"][0]["in_run_test"]) == 4


def test_eval_tables_from_rescored_files():
    args = argparse.Namespace(title="SUPER", source=[
        f"Phase 3, epoch 4={RS}/results__p3__all__4bit_f0_s1337.json",
        f"Phase 3, epoch 4={RS}/results__p3__all__4bit_f1_s1337.json",
        f"Phase 3, epoch 3={RS}/results__p3__all_ep3__4bit_f0_s1337.json"])
    out, lines = S.eval_summary(args)
    assert out["reference"] == "Phase 3, epoch 4" and [s["label"] for s in out["sources"]] == ["Phase 3, epoch 4", "Phase 3, epoch 3"]
    ep4 = out["sources"][0]["cells"]
    assert set(ep4) == {"calibration/format0", "silver/format0", "calibration/format1", "silver/format1"}
    raw = json.loads((ROOT / RS / "results__p3__all__4bit_f0_s1337.json").read_text())["calls"][0]
    assert ep4["calibration/format0"]["substring"]["metrics"]["AVG"] == raw["substring"]["avg6_recomputed"]
    assert round(ep4["calibration/format0"]["substring"]["metrics"]["AVG"], 4) == 0.3006  # verification 3.3-all
    d = out["differences"]["calibration/format0"]["Phase 3, epoch 3"]["substring"]
    assert round(d["AVG"], 3) == round(0.8880 - 0.3006, 3)
    assert any(line.startswith("| V8 range | substring (released) | 0.025 |") for line in lines)
    assert "first_token_piece" not in ep4["calibration/format0"]  # Phase 3 runs have no recorded ids
    assert out["paper"] == {} and not any("paper" in line for line in lines)


def test_eval_tables_carry_the_paper_rows_when_asked():
    args = argparse.Namespace(title="SUPER", paper="all", source=[
        f"Phase 3, epoch 4={RS}/results__p3__all__4bit_f0_s1337.json",
        f"Phase 3, epoch 4={RS}/results__p3__all__4bit_f1_s1337.json"])
    out, lines = S.eval_summary(args)
    assert set(out["paper"]) == {"calibration/format0", "calibration/format1", "silver/format0", "silver/format1"}
    p = out["paper"]["calibration/format0"]
    assert p["table"] == "Table 6" and p["metrics"] == {"FAC": 0.88, "IMP": 0.91, "REV": 0.72, "NEG": 0.94, "SELF_IMP": 0.86, "SELF_REV": 0.73, "AVG": 0.84}
    assert "| calibration/format0 | paper LoCo-LLaMA-2-7B (SUPER) (Table 6) | 0.84 | | | | |" in lines
    assert "| paper LoCo-LLaMA-2-7B (SUPER) (Table 6, p. 21) | paper | 0.88 | 0.91 | 0.72 | 0.94 | 0.86 | 0.73 | 0.84 |  |  |" in lines
    assert "| paper LoCo-LLaMA-2-7B (SUPER) (Table 11, p. 22) | paper | 0.73 | 0.75 | 0.81 | 0.83 | 0.67 | 0.82 | 0.77 |  |  |" in lines
    imp = S.paper_rows("implication")
    assert imp["calibration/format0"]["metrics"]["AVG"] == 0.53 and imp["calibration/format2"]["table"] == "Table 8"


def test_train_overview_ratio_and_phase_3_run_as_its_own_reference():
    out, lines = S.train_summary(argparse.Namespace(runs=["results/p3/3_implication_published_f01_1337", "results/p3/3_all_published_f01_1337"]))
    assert [r["reference"] for r in out["runs"]] == [None, None]
    r = out["runs"][0]
    # verification 3.2-implication: epoch 3 mean 0.2621, epoch 4 mean 30.7876; the ratio from the record's own values
    rec = json.loads((ROOT / "results/p3/3_implication_published_f01_1337/results.json").read_text())
    means = {e["epoch"]: e["mean_loss"] for e in rec["epochs"]}
    assert r["mean_loss_epoch4_over_epoch3"] == means[4] / means[3] and round(r["mean_loss_epoch4_over_epoch3"], 3) == 117.445
    assert [o["run_id"] for o in out["overview"]] == ["3_implication_published_f01_1337", "3_all_published_f01_1337"]
    assert round(out["overview"][1]["mean_loss_epoch4_over_epoch3"], 3) == 5.356
    assert any(line.startswith("| 3_implication_published_f01_1337 | implication | [] | 17,955.4 | 9.2655 | 0.7118 | 0.3128 | 0.2621 | 30.7876 | 117.445 |") for line in lines)
    assert "Phase 3 run, as released (its own reference)." in lines
    assert S.rise_ratio([{"epoch": 3, "mean_loss": 0.0}, {"epoch": 4, "mean_loss": 1.0}]) is None
    assert S.rise_ratio([{"epoch": 4, "mean_loss": 1.0}]) is None


def test_train_phase_4_run_keeps_its_reference_and_the_overview_lists_both_once():
    out, lines = S.train_summary(argparse.Namespace(runs=["results/p4/4_implication_published_f01_1337_F1"]))
    r = out["runs"][0]
    assert r["reference"]["run_id"] == "3_implication_published_f01_1337"
    assert [o["run_id"] for o in out["overview"]] == ["4_implication_published_f01_1337_F1", "3_implication_published_f01_1337"]
    assert round(r["reference"]["mean_loss_epoch4_over_epoch3"], 3) == 117.445
    assert any(line.startswith("Mean loss of epoch 4 divided by the mean loss of epoch 3: ") and "(reference 117.445)" in line for line in lines)
