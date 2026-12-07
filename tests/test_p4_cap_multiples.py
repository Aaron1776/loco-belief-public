"""scripts/p4/cap_multiples.py: batch losses at an integer multiple of the EPS cap."""
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "p4"))
import cap_multiples as cm  # noqa: E402

CAP = -math.log(1e-10)  # 23.025850929940457
F32_CAP = 23.025850296020508  # float32 of -log(1e-10), the value Phase 3 F-IMP logs at five batches of epoch 4
RUN4_B1 = 23.025930404663086  # run 4, epoch 0, batch 1


def test_constants():
    assert cm.CAP == CAP and round(CAP, 4) == 23.0259 and cm.EPS == 1e-10
    import numpy as np
    assert cm.CAP32 == float(np.float32(-np.log(np.float64(1e-10)))) == F32_CAP


@pytest.mark.parametrize("loss, k", [
    (F32_CAP, 1), (F32_CAP + 9e-6, 1), (2 * F32_CAP, 2), (46.051700592041016, 2), (138.1551055908203, 6),
    (RUN4_B1, None), (CAP, 1), (F32_CAP + 2e-5, None), (0.0, None), (23.0, None),
])
def test_tight_rule(loss, k):
    assert cm.tight_multiple(loss) == k


@pytest.mark.parametrize("loss, k", [
    (CAP, 1), (F32_CAP, 1), (RUN4_B1, 1), (2 * CAP, 2), (46.0517, 2), (3 * CAP + 0.00004, 3),
    (0.0, None), (1e-5, None), (23.0, None), (23.0260, None), (23.0258, None), (CAP + 0.0001, None), (22.9, None),
    (46.04482650756836, None), (46.0518, None),
])
def test_cap_multiple_rule(loss, k):
    assert cm.cap_multiple(loss) == k


def _write_run(tmp_path, name, rows, run_id):
    d = tmp_path / name
    d.mkdir()
    (d / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "results.json").write_text(json.dumps({"run_id": run_id, "fixes": []}))
    return d


def test_analyse_counts_k1_and_k2plus_apart_and_names_first_and_last(tmp_path):
    rows = [
        {"epoch": 0, "batch": 0, "loss": 5.0, "format": 0, "n_e1": 0},
        {"epoch": 0, "batch": 1, "loss": F32_CAP, "format": 1, "n_e1": 0},
        {"epoch": 0, "batch": 2, "loss": 2 * CAP, "format": 0, "n_e1": 1},
        {"epoch": 1, "batch": 0, "loss": 0.1, "format": 1, "n_e1": 0},
        {"epoch": 1, "batch": 1, "loss": CAP, "format": 0, "n_e1": 0},
    ]
    d = _write_run(tmp_path, "run", rows, "r")
    res = cm.analyse(str(d))
    # 2 x CAP (float64) is 1.3e-6 from 2 x CAP32, so it is tight as well; RUN4_B1 (8e-5 away) is not
    assert [(e["epoch"], e["k1"], e["k2plus"], e["tight"], e["n_batches"]) for e in res["epochs"]] == [(0, 1, 1, 2, 3), (1, 1, 0, 1, 2)]
    assert res["total_k1"] == 2 and res["total_k2plus"] == 1 and res["total_tight"] == 3 and res["n_batches"] == 5
    assert res["first"] == {"global_batch": 1, "epoch": 0, "batch": 1, "k": 1, "loss": F32_CAP}
    assert res["last"] == {"global_batch": 4, "epoch": 1, "batch": 1, "k": 1, "loss": CAP}
    assert res["epochs"][0]["batches"] == [{"batch": 1, "k": 1, "loss": F32_CAP, "tight": True}, {"batch": 2, "k": 2, "loss": 2 * CAP, "tight": True}]
    rows.append({"epoch": 1, "batch": 2, "loss": RUN4_B1, "format": 0, "n_e1": 0})
    d2 = _write_run(tmp_path, "run2", rows, "r2")
    res2 = cm.analyse(str(d2))
    assert (res2["epochs"][1]["k1"], res2["epochs"][1]["tight"]) == (2, 1)


def test_run4_batch1_counts_by_the_four_decimal_rule_but_not_tightly(tmp_path):
    d = _write_run(tmp_path, "r4", [{"epoch": 0, "batch": 1, "loss": RUN4_B1, "format": 1, "n_e1": 0}], "r4")
    res = cm.analyse(str(d))
    assert res["epochs"][0]["k1"] == 1 and res["epochs"][0]["tight"] == 0
    named = cm.named_batches(str(d), 0, [1])[0]
    assert named["k"] == 1 and named["k_tight"] is None
    assert abs(named["loss_minus_k_cap32"] - (RUN4_B1 - F32_CAP)) < 1e-15 and 7e-5 < named["loss_minus_k_cap32"] < 9e-5


def test_run_without_hits_and_named_batches_without_format(tmp_path):
    rows = [{"epoch": 0, "batch": 0, "loss": 46.04482650756836}, {"epoch": 0, "batch": 1, "loss": 40.419}]
    d = _write_run(tmp_path, "p3", rows, "p3")
    res = cm.analyse(str(d))
    assert res["first"] is None and res["last"] is None and res["total_k1"] == 0
    named = cm.named_batches(str(d), 0, [1])
    assert named == [{"run_id": "p3", "epoch": 0, "batch": 1, "loss": 40.419, "format": None, "n_e1": None, "k": None,
                      "k_tight": None, "loss_minus_k_cap32": None}]


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    a = _write_run(tmp_path, "a", [{"epoch": 0, "batch": 0, "loss": CAP, "format": 1, "n_e1": 0}], "run_a")
    b = _write_run(tmp_path, "b", [{"epoch": 0, "batch": 0, "loss": 1.0}], "run_b")
    out = tmp_path / "cap"
    assert cm.main(["--runs", str(a), str(b), "--batches", f"{a}:0:0", "--out", str(out)]) == 0
    res = json.loads((tmp_path / "cap.json").read_text())
    assert [r["run_id"] for r in res["runs"]] == ["run_a", "run_b"]
    assert res["named_batches"][0]["format"] == 1 and res["named_batches"][0]["k"] == 1
    md = (tmp_path / "cap.md").read_text()
    assert "| 0 | 1 / 0 (1) | 1 | 0 / 0 (1) | 0 |" in md
    assert "| all | 1 / 0 (1) | 1 | 0 / 0 (1) | 0 |" in md
    assert "run_b: none" in md
    assert f"| run_a | 0 | 0 | {CAP} | 1 | 0 | 1 | 1 | {CAP - F32_CAP!r} |" in md
    assert chr(0x2014) not in md
    assert "run_a" in capsys.readouterr().out
