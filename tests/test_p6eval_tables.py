"""Phase 6.6 table tests (scripts/p6/eval_tables.py; D37 h, i), on a synthetic results tree built from the
committed Mondo data with known answer vectors.

The consistency cell prints ratio (consistent/premise-satisfied of chains); undefined denominators print
"undef."; the 2x2 pairs the seed-1337 and seed-1338 jobs of each readout with the range; the sampling
range is 0 for identical answers and the true difference otherwise; the Appendix D record per job.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ontology import metrics as M  # noqa: E402
from src.p6eval import onto_eval as O  # noqa: E402


def _tables():
    spec = importlib.util.spec_from_file_location("p6_tables", ROOT / "scripts/p6/eval_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _tables()


def _res(job):
    return {"condition": "corrected", "eval_seed": 1337, "generation_only": False, "config_path": "c.json", "code_git_hash": "h",
            "upstream_commit": "u", "env_lock": "e", "machine": "m", "model": "x", "model_revision": "r", "wall_time_s": 1.0,
            "peak_mem_gb": 1.0, "data": {}, "checkpoint": None}


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    st, ch, _ = O.load_data(ROOT)
    root = tmp_path_factory.mktemp("eval")
    yes = M.always_true(st)
    no = {s["statement_id"]: "negative" for s in st}
    truth = {s["statement_id"]: "affirmative" if s["label"] == "true" else "negative" for s in st}
    plan = {"p4_implication_F123467_r2": truth, "implication_pub_1338": yes, "implication_ren_LS_1337": truth, "implication_ren_LS_1338": truth,
            "base_4bit": no, "base_4bit_s1338": yes}
    for job, ans in plan.items():
        d = root / job
        d.mkdir()
        (d / "results.json").write_text(json.dumps(_res(job)))
        for k in (0, 1):
            srcs = {s: O.metric_block(st, ch, ans) for s in T.SOURCES}
            (d / f"metrics_f{k}.json").write_text(json.dumps({"format": k, "sources": srcs, "argmax_agreement": {"equal": 3, "with_first_id": 5}}))
    jobs = T.tables(root)
    T.appendix_d(root, jobs)
    return root


def test_write_json_gz_if_large(tmp_path):
    import gzip

    T.write_json_gz_if_large(tmp_path / "a.json", {"x": 1})
    assert json.loads((tmp_path / "a.json").read_text()) == {"x": 1}
    T.write_json_gz_if_large(tmp_path / "a.json", {"x": "y" * 600_000})
    assert not (tmp_path / "a.json").exists() and json.load(gzip.open(tmp_path / "a.json.gz", "rt"))["x"] == "y" * 600_000


def test_cell_format():
    assert T.cell({"consistency": 0.75, "consistent": 3, "premise_satisfied": 4, "chains": 300}) == "0.7500 (3/4 of 300)"
    assert T.cell({"consistency": None, "consistent": 0, "premise_satisfied": 0, "chains": 300}) == "undef. (0/0 of 300)"


def test_summary_and_denominators(tree):
    md = (tree / "summary_p6.md").read_text()
    assert "| Phase 4 run 2, F-IMP, published, seed 1337 | 0 | F4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |" in md
    # truth answers: every premise affirmed, every conclusion correct
    assert "1.0000 (300/300 of 300) | 1.0000 (300/300 of 300) | 1.0000 (300/300 of 300) | 1.0000 (900/900 of 900)" in md
    # all-negative answers: no premise affirmed
    assert "undef. (0/0 of 300)" in md and "undef. (0/0 of 900)" in md
    assert "| always true | 0, 1 |" in md


def test_two_by_two(tree):
    t = json.loads((tree / "two_by_two.json").read_text())
    c = t["F-IMP"]["0"]["first_word"]["pooled"]["published"]
    assert c["true"]["seed1337"]["consistency"] == 1.0 and c["true"]["seed1338"]["consistency"] == 1.0
    assert c["false"]["seed1337"]["consistency"] == 1.0 and c["false"]["seed1338"]["consistency"] == 0.0 and c["false"]["range"] == 1.0
    assert t["F-IMP"]["0"]["renormalized"]["d2"]["renormalized"]["true"]["range"] == 0.0
    assert "SUPER" not in t


def test_sampling_range(tree):
    import gzip

    p = tree / "summary_p6.json"
    sr = json.loads(p.read_text() if p.exists() else gzip.open(str(p) + ".gz", "rt").read())["sampling_range"]
    rows = [r for r in sr if r["pair"] == ["base_4bit", "base_4bit_s1338"]]
    assert len(rows) == 4
    r = rows[0]
    assert r["statement_accuracy"] == pytest.approx(abs((900 / 4647) - (3747 / 4647)))
    assert r["true/pooled"] is None  # all-negative premises: undefined on one side


def test_appendix_d(tree):
    a = json.loads((tree / "implication_ren_LS_1337" / "results_appendix_d.json").read_text())
    assert a["phase"] == "6" and set(a["eval"]) == {"mondo/format0", "mondo/format1"}
    assert set(a["eval"]["mondo/format0"]) == set(T.SOURCES)
