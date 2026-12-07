"""Phase 5 cross-format spread (scripts/p5/spread.py; D29 c, D30). CPU, fixtures only."""
import importlib.util
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _module():
    spec = importlib.util.spec_from_file_location("p5_spread", ROOT / "scripts/p5/spread.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cell(v):
    m = {k: v for k in ("FAC", "AVG", "IMP", "REV", "NEG", "SELF_IMP", "SELF_REV")}
    return {"substring": {"metrics": dict(m)}, "first_word": {"metrics": {k: 1 - x for k, x in m.items()}}}


def test_max_minus_min_and_population_sd_per_split_and_scorer():
    S = _module()
    vals = {0: 0.80, 1: 0.82, 2: 0.70, 3: 0.90}
    cells = {f"calibration/format{k}": cell(v) for k, v in vals.items()}
    cells.update({"silver/format0": cell(0.5), "silver/format1": cell(0.6)})
    rows = S.compute([("ck", cells, [])])
    got = {(r["split"], r["scorer"]): r for r in rows}
    assert set(got) == {("calibration", "substring"), ("calibration", "first_word"), ("silver", "substring"), ("silver", "first_word")}
    r = got[("calibration", "substring")]
    assert r["formats"] == [0, 1, 2, 3]
    assert abs(r["max_minus_min"]["AVG"] - 0.20) < 1e-12
    assert abs(r["pstdev"]["FAC"] - statistics.pstdev(list(vals.values()))) < 1e-12
    r = got[("silver", "first_word")]
    assert r["formats"] == [0, 1] and abs(r["max_minus_min"]["NEG"] - 0.1) < 1e-12 and abs(r["pstdev"]["NEG"] - 0.05) < 1e-12


def test_a_split_with_one_format_has_no_spread():
    S = _module()
    rows = S.compute([("ck", {"calibration/format0": cell(0.8)}, [])])
    assert rows == []
