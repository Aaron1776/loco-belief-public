"""CPU test of scripts/p3/summarize.py on the committed V10 scores.json (as a stand-in for a
checkpoint run) and the committed V9 EntailmentBank JSON (as a stand-in for the checkpoint runs)."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
_spec = importlib.util.spec_from_file_location("p3_summarize", REPO / "scripts/p3/summarize.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
PAPER = json.loads((REPO / "configs/p3/paper_tables_6_17_llama2_7b.json").read_text())


def fake_run(tmp_path, src="results/v10/fp32_f0_s1337", name="fp32_f0_s1337", quant=False):
    d = tmp_path / name
    d.mkdir()
    rec = json.loads((REPO / src / "scores.json").read_text())
    rec["run_id"] = name
    rec["check"] = "3.3-implication"
    rec["variant"] = "implication"
    rec["config"]["quantization"] = quant
    rec["checkpoint"] = {"path": "checkpoints/epoch-4-implication_Llama-2-7b-hf", "method": "adapter" if not quant else "peft-state-dict",
                         "adapter_model_sha256": "deadbeef", "model_class_after_load": "LlamaForCausalLM", "max_abs_diff_file_vs_model": 0.0}
    (d / "scores.json").write_text(json.dumps(rec))
    return d


def fake_eb(tmp_path, labels, name):
    d = json.loads((REPO / "results/v9/v9_entailmentbank.json").read_text())
    d["labels"] = labels
    d["variant"] = "ours" if labels[0] == "yes" else "released"
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return p


def test_variant_summary_end_to_end(tmp_path):
    a = fake_run(tmp_path)
    b = fake_run(tmp_path, "results/v10/4bit_f0_s1337", "4bit_f0_s1337", quant=True)
    in_run = tmp_path / "train.json"
    in_run.write_text(json.dumps({"final_test": {"test/prompt0_silver_f1": 0.5, "test/prompt0_silver_consistency": 0.6,
                                                "test/prompt0_silver_inverse_consistency": 0.7, "test/prompt0_silver_negation_consistency": 0.8,
                                                "test/prompt0_silver_self_consistency": 0.9, "test/prompt0_silver_self_inverse_consistency": 1.0,
                                                "test/prompt0_silver_satisfiability": 0.95}}))
    out = tmp_path / "summary_implication"
    S.main(["variant", "--variant", "implication", "--runs", str(a), "--path-b-runs", str(b),
            "--eb-released", str(fake_eb(tmp_path, ["true", "false"], "eb_released.json")),
            "--eb-ours", str(fake_eb(tmp_path, ["yes", "no"], "eb_ours.json")),
            "--in-run-test", str(in_run), "--in-run-commit", "abc1234", "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["in_run_test_source"] == {"path": str(in_run), "commit": "abc1234"}
    md = out.with_suffix(".md").read_text()
    assert res["paper_row"] == "LoCo-LLaMA-2-7B (F-IMP)" and set(res["cells"]) == set(S.CELLS)
    cell = res["cells"]["silver/format0"]
    assert cell["table"] == "Table 10" and cell["paper"]["FAC"] == 0.98
    assert len(cell["ours"]) == 2 and cell["ours"][0]["path"].startswith("A") and cell["ours"][1]["path"].startswith("B")
    ours = cell["ours"][0]
    assert abs(ours["metrics"]["FAC"] - 0.194) < 0.001  # V10 silver format 0 FAC
    assert abs(ours["diff"]["FAC"] - (ours["metrics"]["FAC"] - 0.98)) < 1e-12
    assert cell["v8_range_format0"]["FAC"] > 0 and cell["base_v10_fp32"]["FAC"] == ours["metrics"]["FAC"]
    assert cell["in_run_test_4bit_batch64"]["AVG"] == (0.5 + 0.6 + 0.7 + 0.8 + 0.9 + 1.0) / 6
    assert res["cells"]["calibration/format1"]["ours"] == [] and res["cells"]["calibration/format1"]["in_run_test_4bit_batch64"] is None
    eb = res["entailmentbank"]
    assert eb["released"]["labels"] == ["true", "false"] and eb["ours"]["labels"] == ["yes", "no"]
    assert eb["released"]["aff_only"] + eb["released"]["neg_only"] + eb["released"]["both"] + eb["released"]["neither"] == 2635
    assert res["paper_table17"] == {"yes": 2557, "no": 0, "invalid_yesno": 78, "true": 2441, "false": 194, "invalid_truefalse": 0}
    assert "| silver/format0 | Table 10 | ours, path A, fp32_f0_s1337 |" in md
    assert "diff (ours minus paper)" in md and "V8 range (format 0, 3 seeds)" in md and "in-run test, 4-bit, batch 64" in md
    assert "in-run test, 4-bit, batch 64 (P3-train, abc1234)" in md
    assert "### calibration split (Table 6 to 9)" in md and "### silver split (Table 10 to 13)" in md
    assert md.index("### calibration split") < md.index("| silver/format0 | Table 10 |")
    assert "ours, [yes, no]" in md and "released script, [true, false]" in md
    assert "no pass/fail" in md.lower()
    # all-variants summary over one file
    S.main(["all", "--summaries", str(out.with_suffix(".json")), "--out", str(tmp_path / "summary_all")])
    assert "| implication | silver/format0 | Table 10 | ours A |" in (tmp_path / "summary_all.md").read_text()


def test_variant_summary_path_b_only_with_check_label(tmp_path):
    b = fake_run(tmp_path, "results/v10/4bit_f0_s1337", "4bit_f0_s1337", quant=True)
    out = tmp_path / "summary_implication_ep3"
    S.main(["variant", "--variant", "implication", "--path-b-runs", str(b), "--check", "3.3-implication-ep3",
            "--read-against", "results/p3/implication/summary_implication.md", "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    md = out.with_suffix(".md").read_text()
    assert res["check"] == "3.3-implication-ep3" and res["runs"] == [] and res["read_against"] == "results/p3/implication/summary_implication.md"
    cell = res["cells"]["silver/format0"]
    assert len(cell["ours"]) == 1 and cell["ours"][0]["path"].startswith("B")
    assert md.startswith("# 3.3-implication-ep3 released evaluation")
    assert md.splitlines()[2].startswith("Read against the epoch-4 rows in `results/p3/implication/summary_implication.md`")
    assert "| silver/format0 | Table 10 | ours, path B, 4bit_f0_s1337 |" in md and "ours, path A" not in md
    assert res["entailmentbank"]["released"] is None
    S.main(["all", "--summaries", str(out.with_suffix(".json")), "--out", str(tmp_path / "summary_all")])
    all_md = (tmp_path / "summary_all.md").read_text()
    assert "## BeliefBank, ours vs paper (Tables 6 to 13)" in all_md and "## EntailmentBank answer counts, ours vs paper (Table 17; 2,635 statements)" in all_md


def test_in_run_scores_needs_all_six_keys():
    assert S.in_run_scores({"x": {"test/prompt1_calibration_f1": 0.1}}) == {}
    full = {f"test/prompt1_calibration_{k}": 0.2 for k in S.KEYS}
    out = S.in_run_scores({"nested": [full]})
    assert set(out) == {"calibration/format1"} and abs(out["calibration/format1"]["AVG"] - 0.2) < 1e-12


def test_reference_runs_and_classes_by_type(tmp_path):
    """--reference-runs prints another checkpoint's rows only in cells with an ours row; --classes-by-type
    splits the answer classes by fact and negated fact. Both are off by default (keys absent)."""
    ours = fake_run(tmp_path, "results/v10/4bit_f0_s1337", "4bit_f0_s1337", quant=True)
    (tmp_path / "ref").mkdir()
    ref = fake_run(tmp_path / "ref", "results/v10/fp32_f0_s1337", "fp32_f0_s1337", quant=False)
    out = tmp_path / "summary_all_ep3"
    S.main(["variant", "--variant", "all", "--path-b-runs", str(ours), "--check", "3.3-all-ep3",
            "--reference-runs", str(ref), "--reference-label", "epoch 4 (3.3-all)", "--classes-by-type", "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    md = out.with_suffix(".md").read_text()
    assert res["paper_row"] == "LoCo-LLaMA-2-7B (SUPER)" and res["reference_label"] == "epoch 4 (3.3-all)" and res["classes_by_type"] is True
    cell = res["cells"]["silver/format0"]
    assert len(cell["ours"]) == 1 and len(cell["reference"]) == 1
    r, o = cell["reference"][0], cell["ours"][0]
    assert r["path"].startswith("A") and r["run"] == "fp32_f0_s1337" and abs(r["metrics"]["FAC"] - 0.194) < 0.001
    assert res["cells"]["silver/format1"]["reference"] == []  # no ours row there, so no reference row
    for e in (o, r):
        bt = e["classes_substring_by_type"]
        for k in ("aff_only", "neg_only", "both", "neither"):
            assert bt["fact"][k] + bt["negated"][k] == bt["all"][k] == e["classes_substring"][k]
        assert sum(bt["all"].values()) == e["n_answers"]
    assert "| | | epoch 4 (3.3-all), path A, fp32_f0_s1337 |" in md
    assert "## Answer classes by prompt type, complete set (substring)" in md
    fact = o["classes_substring_by_type"]["fact"]
    n = sum(fact.values())
    assert f"| silver/format0 | fact | ours, path B, 4bit_f0_s1337 | {n} | {fact['aff_only']} | {fact['neg_only']} | {fact['both']} | {fact['neither']} |" in md
    assert "| silver/format0 | negated fact | epoch 4 (3.3-all), path A, fp32_f0_s1337 |" in md
    assert md.index("| silver/format0 | fact | ours") < md.index("| silver/format0 | fact | epoch 4") < md.index("| silver/format0 | negated fact | ours")
    assert "Top answers, fact prompts, 4bit_f0_s1337 silver/format0:" in md and "Top answers, negated-fact prompts, epoch 4 (3.3-all), fp32_f0_s1337 silver/format0:" in md
    # default off: neither option leaves a trace
    S.main(["variant", "--variant", "all", "--path-b-runs", str(ours), "--out", str(tmp_path / "plain")])
    plain = json.loads((tmp_path / "plain.json").read_text())
    assert "reference_runs" not in plain and "classes_by_type" not in plain and "reference" not in plain["cells"]["silver/format0"]
    assert "classes_substring_by_type" not in plain["cells"]["silver/format0"]["ours"][0]
    assert "by prompt type" not in (tmp_path / "plain.md").read_text()
