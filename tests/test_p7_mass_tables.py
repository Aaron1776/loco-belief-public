"""7.0 table tests (scripts/p7/mass_tables.py; D39 f) on synthetic records: the belief split at
renormalized P(true) > 0.5 (strict), the median label-pair mass per split, the argmax piece counts, the
complete-segment filter for BeliefBank, the statement kind and label for Mondo."""
import csv
import gzip
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p7_mass_tables", ROOT / "scripts/p7/mass_tables.py")
MT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MT)


def _gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_summarize_split_and_medians():
    recs = [{"kind": "fact", "ren_aff": 0.9, "pair_mass": 0.5, "argmax_piece": "a"},
            {"kind": "fact", "ren_aff": 0.7, "pair_mass": 0.1, "argmax_piece": "a"},
            {"kind": "fact", "ren_aff": 0.6, "pair_mass": 0.3, "argmax_piece": "b"},
            {"kind": "fact", "ren_aff": 0.5, "pair_mass": 0.2, "argmax_piece": "c"},
            {"kind": "negated", "ren_aff": 0.1, "pair_mass": 0.4, "argmax_piece": "d"}]
    s = MT.summarize(recs, lambda r: r["kind"])
    assert s["fact|true"]["rows"] == 3 and s["fact|true"]["median_pair_mass"] == 0.3
    assert s["fact|true"]["top_argmax"] == [["a", 2], ["b", 1]]
    assert s["fact|false"]["rows"] == 1 and s["fact|false"]["median_pair_mass"] == 0.2  # 0.5 is false
    assert s["negated|false"]["top_argmax"] == [["d", 1]]


def test_beliefbank_and_mondo(tmp_path, monkeypatch):
    rec = lambda seg, kind, ra, m, p, sid=None: {"segment": seg, "kind": kind, "ren_aff": ra, "pair_mass": m, "argmax_piece": p, "statement_id": sid}  # noqa: E731
    for k in (0, 1):
        _gz(tmp_path / "results/p5b/base_4bit" / f"f{k}" / "records.jsonl.gz",
            [rec("complete", "fact", 0.9, 0.01, "1"), rec("antecedents", "fact", 0.1, 0.9, "0")])
        _gz(tmp_path / "results/p6/eval/base_4bit" / f"prob_f{k}" / "records.jsonl.gz",
            [rec(None, None, 0.9, 0.02, "1", "s1"), rec(None, None, 0.2, 0.03, "0", "s2")])
    st = tmp_path / MT.STATEMENTS
    st.parent.mkdir(parents=True)
    with open(st, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["statement_id", "kind", "label"])
        w.writerows([["s1", "subclass", "true"], ["s2", "subclass", "false"]])
    bb = MT.beliefbank(tmp_path)
    assert list(bb) == ["base_4bit"] and list(bb["base_4bit"]["formats"]["0"]) == ["fact|true"]  # complete segment only
    mo = MT.mondo(tmp_path)
    assert set(mo["base_4bit"]["formats"]["1"]) == {"subclass/true|true", "subclass/false|false"}
    md = "\n".join(MT.markdown(bb, mo))
    assert "| base model | 0 | fact | true | 1 | 0.010000 | `1` 1 |" in md
