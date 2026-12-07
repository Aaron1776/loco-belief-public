"""CPU tests for scripts/p4/train_log_tables.py (loss-rise window and the comparison of two
per-batch training logs). No model."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("train_log_tables", ROOT / "scripts/p4/train_log_tables.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def write_run(tmp_path, name, losses_by_epoch, extra=None, fixes=()):
    d = tmp_path / name
    d.mkdir()
    with open(d / "train_log.jsonl", "w") as f:
        for e, losses in enumerate(losses_by_epoch):
            for b, x in enumerate(losses):
                row = {"epoch": e, "batch": b, "loss": x, "t": 0.0}
                if extra:
                    row.update(extra(e, b))
                f.write(json.dumps(row) + "\n")
    (d / "results.json").write_text(json.dumps({"run_id": name, "variant": "implication", "fixes": list(fixes)}))
    return d


def test_rise_window_uses_logged_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "REPO", tmp_path)
    prev = [1.0, 5.0, 2.0] + [0.5] * 20
    last = [0.1] * 12 + [6.0] + [0.2] * 5 + [9.0] + [0.3] * 4
    write_run(tmp_path, "run", [prev, last], extra=lambda e, b: {"n_e1": int(b == 12), "format": b % 2})
    r = T.rise("run")
    assert r["previous_epoch_max_loss"] == 5.0 and r["previous_epoch_max_batch"] == 1
    assert r["first_batch_above_previous_max"] == 12 and r["n_batches_above_previous_max"] == 2
    assert [w["batch"] for w in r["window"]] == list(range(2, 23)) and r["window"][10] == {"epoch": 1, "batch": 12, "offset": 0, "loss": 6.0, "format": 0, "n_e1": 1}
    assert r["formats"] == {"method": "logged per batch (--observe-e1)", "verified": True}
    assert r["batches_above_previous_max_by_format"] == {"0": 2, "1": 0}
    assert any("| 1 | 12 | +0 | 6.0000 | 0 | 1 |" == line for line in T.rise_markdown([r]))


def test_rise_window_continues_into_the_previous_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "REPO", tmp_path)
    prev = [1.0] * 30
    last = [0.5, 0.5, 2.0] + [0.1] * 27
    write_run(tmp_path, "run", [prev, last], extra=lambda e, b: {"n_e1": 0, "format": e})
    r = T.rise("run")
    assert r["first_batch_above_previous_max"] == 2
    assert [(w["epoch"], w["batch"]) for w in r["window"]] == [(0, b) for b in range(22, 30)] + [(1, b) for b in range(0, 13)]
    assert [w["offset"] for w in r["window"]] == list(range(-10, 11)) and r["window"][0]["format"] == 0 and r["window"][-1]["format"] == 1


def test_rise_without_a_rise(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "REPO", tmp_path)
    write_run(tmp_path, "run", [[3.0, 2.0], [1.0, 0.5]], extra=lambda e, b: {"n_e1": 0, "format": 0})
    r = T.rise("run")
    assert r["first_batch_above_previous_max"] is None and r["window"] == []


def test_compare_finds_the_first_difference_and_the_e1_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "REPO", tmp_path)
    base = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    fixed = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.5, 7.25, 8.0]]
    write_run(tmp_path, "p3", base)
    write_run(tmp_path, "p4", fixed, extra=lambda e, b: {"n_e1": int((e, b) == (1, 1)), "format": 0})
    c = T.compare("p3", "p4")
    assert c["n_compared"] == 8 and c["n_identical_losses"] == 6 and c["max_abs_diff"] == 0.5
    assert c["first_batch_with_a_nonzero_difference"] == {"global_batch": 5, "epoch": 1, "batch": 1, "loss_a": 6.0, "loss_b": 6.5,
                                                         "abs_diff": 0.5, "n_e1_in_batch": 1}
    assert c["e1_counts_from"] == "b" and c["n_batches_with_an_e1_sample"] == 1 and c["n_e1_samples"] == 1
    assert c["first_batch_with_an_e1_sample"]["global_batch"] == 5
    assert c["before_first_e1_batch"] == {"n": 5, "n_identical_losses": 5, "max_abs_diff": 0.0}
    assert c["first_difference_is_at_or_after_first_e1_batch"] is True


def test_compare_identical_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "REPO", tmp_path)
    write_run(tmp_path, "a", [[1.0, 2.0]])
    write_run(tmp_path, "b", [[1.0, 2.0]])
    c = T.compare("a", "b")
    assert c["first_batch_with_a_nonzero_difference"] is None and c["n_identical_losses"] == 2 and c["e1_counts_from"] is None
