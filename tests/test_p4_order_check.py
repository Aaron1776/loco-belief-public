"""CPU tests for scripts/p4/order_check.py on committed run directories."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("p4_order_check", ROOT / "scripts/p4/order_check.py")
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)

P3 = "results/p3/3_implication_published_f01_1337"
RUN1 = "results/p4/4_implication_published_f01_1337_F1"


def test_run_1_saw_the_batches_of_phase_3():
    res = O.compare(RUN1, P3)
    assert res["epochs_compared"] == [0, 1, 2, 3, 4] and res["same_order"] is True
    for r in res["epochs"]:
        assert r["hashes"]["torch_cpu"]["equal"] and r["hashes"]["python_random"]["equal"]
        assert r["formats"]["method"] == "draw counts of the epoch"  # Phase 3 did not log the format per batch
        assert "e1_batches" not in r
    assert res["epochs"][0]["hashes"]["torch_cpu"]["run"].startswith("c0c6ac47f8bf")


def test_smoke_runs_made_before_the_smoke_cut_was_corrected_are_flagged():
    """Both smoke runs predate the corrected smoke cut (4.1-gpu): the F1-only one has run 1's generator
    states and formats but other batches, which the E1 lists show; the all-fixes one has another
    torch CPU state as well."""
    r2 = O.compare("results/p4/smoke_r2_4_implication_published_f01_1337_F1", RUN1, epochs=[0])
    row = r2["epochs"][0]
    assert all(row["hashes"][n]["equal"] for n in ("python_random", "torch_cpu", "cuda"))
    assert row["formats"] == {"method": "per batch", "n_compared": 3, "n_run": 3, "n_ref": 198, "equal": True}
    assert row["e1_batches"] == {"n_compared": 3, "run": [2], "ref": [], "equal": False} and r2["same_order"] is False
    bad = O.compare("results/p4/smoke_4_implication_published_f01_1337_F123467", RUN1, epochs=[0])
    assert bad["same_order"] is False and bad["epochs"][0]["hashes"]["torch_cpu"]["equal"] is False
    assert any(line.startswith("| 0 |") and "False" in line for line in O.markdown(bad))


def test_e1_batch_lists_are_compared_where_both_runs_logged_them():
    res = O.compare(RUN1, RUN1, epochs=[0])
    assert res["epochs"][0]["e1_batches"]["run"] == [19, 23, 51, 78, 104, 105, 116, 122, 132, 151]
    assert res["epochs"][0]["e1_batches"]["equal"] is True and res["same_order"] is True
