"""7.4 comparison (scripts/p7/compare.py; D38 d, D39 e). CPU only.

The Phase 4 and Phase 5 cells it reads agree with the tables already generated from the same files: the P5b
summary (readings and the generation AVG of formats 0 and 1, epoch 4; both seeds) and the 6.6 summary (Mondo statement
accuracy and pooled consistency); a missing file is listed and leaves its cells empty; --require-complete
exits 1 then.
"""
import gzip
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _cmp():
    spec = importlib.util.spec_from_file_location("p7_compare", ROOT / "scripts/p7/compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows_by_tag(d):
    return {r["tag"]: r for rows in d["rows"].values() for r in rows}


def test_cells_agree_with_the_p5b_and_p66_tables():
    p5b, p6 = ROOT / "results/p5b/summary_p5b.json", ROOT / "results/p6/eval/summary_p6.json.gz"
    if not p5b.exists() or not p6.exists():
        pytest.skip("generated summaries not present")
    c = _cmp()
    d = c.collect()
    assert not [m for m in d["missing"] if "/p7/" not in m]
    rows = _rows_by_tag(d)
    s5b = json.loads(p5b.read_text())["rows"]
    checked = 0
    for r in s5b:
        if r["tag"] not in rows:
            continue
        mine = rows[r["tag"]]
        x = mine["readings"][f"format{r['format']}"]
        assert x["avg"] == {k: r["avg"][k] for k in ("published", "renormalized")}
        assert x["beliefs_complete"] == r["beliefs_complete"]
        assert x["top_argmax_fact"] == r["stats"]["top_argmax_fact"]
        g = mine["generation"][f"epoch4/format{r['format']}"]
        assert (g["f4_avg"], g["substring_avg"]) == (r["avg"]["first_word"], r["avg"]["substring"])
        checked += 1
    assert checked == 16  # eight tags x formats 0 and 1
    with gzip.open(p6, "rt") as f:
        jobs = json.load(f)["jobs"]
    mondo_dirs = {lab: jdir for rws in c.ROWS.values() for lab, _, tag, _, jdir, _, _ in rws}
    checked = 0
    for r in _rows_by_tag(d).values():
        job = Path(mondo_dirs[r["label"]]).name
        if job not in jobs:
            continue
        for k, cell in r["mondo"].items():
            m = jobs[job]["metrics"][k[-1]]["sources"]
            for src, v in cell["sources"].items():
                assert v["statement_accuracy"] == m[src]["statement_accuracy"]["accuracy"]
                assert v["pooled"]["false"]["consistency"] == m[src]["pooled"]["false"]["consistency"]
                assert v["balanced"] == m[src]["pooled"]["balanced"]["consistency"]
                checked += 1
    assert checked == 8 * 2 * 5


def test_missing_files_are_listed(tmp_path, monkeypatch):
    c = _cmp()
    monkeypatch.setattr(c, "REPO", tmp_path)
    d = c.collect()
    assert len(d["missing"]) == 12 * (6 + 2 + 2 + 2) + 2
    assert all(not r["generation"] and not r["mondo"] for rows in d["rows"].values() for r in rows)
    assert "Missing source files:" in "\n".join(c.markdown(d))
    assert c.main(["--out", "o/summary", "--require-complete"]) == 1
    assert (tmp_path / "o/summary.md").exists()


def test_range_rows(tmp_path):
    c = _cmp()
    d = c.collect()
    text = "\n".join(c.markdown(d))
    for readout in ("published", "renormalized"):
        assert f"| range, {readout} | 4 | 0 |" in text
    imp = {r["tag"]: r for r in d["rows"]["F-IMP"]}
    a, b = imp["implication_F123467_r2"], imp["implication_pub_1338"]
    want = abs(a["generation"]["epoch4/format0"]["f4_avg"] - b["generation"]["epoch4/format0"]["f4_avg"])
    assert f"| range, published | 4 | 0 | {want:.4f} |" in text

