"""Phase 5 cell table (scripts/p5/summarize.py cells; D30). CPU, fixtures only."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _module():
    spec = importlib.util.spec_from_file_location("p5_summarize", ROOT / "scripts/p5/summarize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def entry(avg_sub, avg_f4):
    c = {"affirmative": 3, "negative": 1, "invalid": 0}
    return {"substring": {"metrics": {"AVG": avg_sub}, "fact": c, "negated": c},
            "first_word": {"metrics": {"AVG": avg_f4}, "fact": c, "negated": c}}


def test_two_seed_range_per_cell_and_scorer(monkeypatch):
    M = _module()
    data = {"implication|renormalized LS|1337|4": {"calibration/format0": entry(0.80, 0.82)},
            "implication|renormalized LS|1338|4": {"calibration/format0": entry(0.74, 0.85)},
            "implication|renormalized EPS|1337|4": {"calibration/format0": entry(0.70, 0.71)}}
    stub = SimpleNamespace(load_sources=lambda specs: [(s.split("=")[0], data[s.split("=")[0]], [{"file": s.split("=")[1]}]) for s in specs],
                           paper_rows=lambda v: {}, v8_ranges=lambda: {})
    monkeypatch.setattr(M, "_summarize", lambda: stub)
    rows, at, _ = M.build_cells([f"{k}=x.json" for k in data])
    by = {r["condition"]: r for r in rows}
    assert abs(by["renormalized LS"]["range"]["substring"] - 0.06) < 1e-12
    assert abs(by["renormalized LS"]["range"]["first_word"] - 0.03) < 1e-12
    assert by["renormalized EPS"]["range"] == {"substring": None, "first_word": None}  # one seed: no range
    md = "\n".join(M.cells_markdown(rows, at, "t"))
    assert "| renormalized LS | 4 | 0.8000 | 0.7400 | 0.0600 | 0.8200 | 0.8500 | 0.0300 |" in md
