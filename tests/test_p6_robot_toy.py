"""6.1 and 6.2 integration on the toy fixture: ROBOT, ELK and HermiT in loco-p6onto.

Skipped where Java or the pinned robot.jar is absent (the Mac). Runs the same checks as
scripts/p6/toolcheck.py and the full survey driver on the toy with expected numbers."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ontology import robot  # noqa: E402

pytestmark = pytest.mark.skipif(not robot.available(), reason="needs java and the pinned robot.jar (container loco-p6onto)")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_toolcheck_all_pass(tmp_path):
    res = _load("p6_toolcheck", "scripts/p6/toolcheck.py").run_checks(tmp_path)
    failed = [c for c in res["checks"] if not c["pass"]]
    assert not failed, failed
    assert res["total"] == 19


def test_survey_toy(tmp_path):
    mod = _load("p6_survey", "scripts/p6/survey.py")
    mod.main(["--ontology", "toy", "--out-dir", str(tmp_path / "toy"), "--work-dir", str(tmp_path / "work")])
    rec = json.loads((tmp_path / "toy" / "survey.json").read_text())
    assert rec["status"] == "complete"
    assert rec["header"]["version_iri"] == ["http://example.org/toy/releases/2026-11-17/toy.owl"]
    assert rec["header"]["imports"] == []
    assert rec["elk"] == {"exit": 0, "unsatisfiable": []}
    assert rec["hermit"]["exit"] == 0 and rec["hermit"]["classes_with_different_ancestors"] == 0
    a = rec["agreement"]
    assert (a["owlapi_class_count"], a["jena_named_owl_class"]) == (11, 11)
    assert (a["owlapi_SubClassOf"], a["jena_subClassOf_triples"], a["jena_subClassOf_named_named"],
            a["jena_subClassOf_named_anonymous"]) == (9, 9, 8, 1)
    assert (a["owlapi_EquivalentClasses"], a["jena_equivalentClass_named_anonymous"]) == (1, 1)
    assert (a["owlapi_DisjointClasses"], a["jena_disjointWith_triples"], a["jena_AllDisjointClasses_nodes"]) == (2, 1, 1)
    own = rec["scopes"]["own"]
    assert own["classes"] == 9
    assert own["inferred_multiple_parents"]["classes_with_2plus_parents"] == 1
    assert own["asserted_multiple_parents"]["classes_with_2plus_parents"] == 0
    assert own["inferred_depth_histogram"] == {"0": 1, "1": 3, "2": 5}
    assert own["longest_path_up_at_least"] == {"1": 8, "2": 5, "3": 1, "4": 0}
    d = own["disjointness"]
    assert (d["entailed_disjoint_pairs"], d["classes_in_a_disjoint_pair"], d["classes_own_partner"]) == (15, 7, 0)
    assert own["disjoint_participants_operand_distance_histogram"] == {"0": 5, "1": 2}
    assert own["disjoint_participants_depth_histogram"] == {"1": 2, "2": 5}
    assert own["relations_top"][0]["label"] == "located in" and own["relations_top"][0]["subclass_some"] == 1
    assert rec["scopes"]["all"]["classes"] == 10
    lines = (tmp_path / "toy" / "disjoint_axioms.tsv").read_text().splitlines()
    assert len(lines) == 3 and lines[1].split("\t")[1] == "disjointWith"
    # The table generator runs on the toy output.
    tables = _load("p6_survey_tables", "scripts/p6/survey_tables.py")
    tables.main(["--keys", "toy", "--survey-dir", str(tmp_path), "--out", str(tmp_path / "t.md")])
    md = (tmp_path / "t.md").read_text()
    assert "| entailed-disjoint pairs (distinct classes, deduplicated) | 15 | 15 |" in md
