"""8.1 table (scripts/p8/consistency_s.py): runs on the committed stored answers, reproduces D34 in every
block, labels Consistency-S post-hoc (D40 d), and adds the two-label row to the 2x2 layout. CPU only."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_table_on_the_stored_answers(tmp_path):
    if not (ROOT / "results/p7/eval/all_mass_1337/mondo/metrics_f0.json").exists():
        pytest.skip("stored answers not present")
    spec = importlib.util.spec_from_file_location("p8_cs", ROOT / "scripts/p8/consistency_s.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    d = m.compute()
    assert len(d["jobs"]) + len(d["absent_jobs"]) == 20 and set(d["absent_jobs"]) <= {"implication_mass_1338", "all_mass_1338"}
    assert all(len(j["formats"]) == 2 for j in d["jobs"].values())
    md, rows = m.markdown(d)
    text = "\n".join(md)
    two_seeds = "all_mass_1338" in d["jobs"]
    assert "post-hoc (D40 d)" in md[0] and ("| two-label |" if two_seeds else "| two-label (one seed) |") in text
    assert len(rows["SUPER"]["0"]["first_word"]["pooled"]["two-label"]["jobs"]) == (2 if two_seeds else 1)
    assert set(rows) == {"F-IMP", "SUPER"} and "two-label" in rows["SUPER"]["0"]["first_word"]["pooled"]
    c = d["jobs"]["all_mass_1337"]["formats"]["0"]["first_word"]
    assert c["consistency_s"]["pooled"]["true"]["consistency_s"] == c["d34"]["pooled"]["true"]["consistency"]
    assert c["consistency_s"]["pooled"]["false"]["disjoint_answered_true_among_s"] == c["d34"]["pooled"]["false"]["premise_satisfied"]


def test_two_seed_two_label_row(monkeypatch):
    if not (ROOT / "results/p7/eval/all_mass_1337/mondo/metrics_f0.json").exists():
        pytest.skip("stored answers not present")
    spec = importlib.util.spec_from_file_location("p8_cs2", ROOT / "scripts/p8/consistency_s.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    real = m.jobs

    def stand_in():  # the seed-1338 jobs read the seed-1337 answers, so every two-label range is 0
        out = [j for j in real() if not j[0].endswith("mass_1338")]
        return out + [(t.replace("1337", "1338"), "stand-in", d) for t, _, d in out if t.endswith("mass_1337")]

    monkeypatch.setattr(m, "jobs", stand_in)
    d = m.compute()
    assert d["absent_jobs"] == [] and len(d["jobs"]) == 20
    md, rows = m.markdown(d)
    text = "\n".join(md)
    assert "| two-label (one seed) |" not in text and "| pooled | two-label | " in text
    cell = rows["SUPER"]["0"]["first_word"]["pooled"]["two-label"]
    assert cell["jobs"] == ["all_mass_1337", "all_mass_1338"] and cell["false_s"][0] == cell["false_s"][1]
    assert "| pooled | two-label | " in text and "range 0.0000" in text
