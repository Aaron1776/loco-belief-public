"""6.2 survey analysis (src/ontology/survey.py) and the TSV parser (src/ontology/robot.py), pure
Python. The graph below is the toy fixture's inferred hierarchy (tests/fixtures/p6/toy.owl)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ontology import robot, survey  # noqa: E402

T = "http://example.org/toy/TOY_"
OWN = T


def t(n):
    return T + f"{n:04d}"


# Inferred direct hierarchy of the toy (what ELK and HermiT give, verified in the container test).
INFERRED_ROWS = [{"c": t(c), "p": t(p)} for c, p in
                 [(2, 1), (3, 1), (4, 2), (5, 2), (8, 2), (7, 3), (9, 1), (10, 4), (10, 9), (11, 1)]]
CLASS_ROWS = ([{"c": t(n), "label": f"c{n}", "dep": None} for n in (1, 2, 3, 4, 5, 7, 8, 9, 10)]
              + [{"c": t(11), "label": "obsolete", "dep": True},
                 {"c": "http://example.org/other/OTH_0001", "label": "lung", "dep": None}])
AXIOMS = survey.disjoint_axioms(
    [{"a": t(2), "b": t(3)}],
    [{"ax": "_:b1", "m": t(4)}, {"ax": "_:b1", "m": t(5)}, {"ax": "_:b1", "m": t(8)}],
    [])


def test_parse_term_forms():
    assert robot.parse_term("<http://x/A>") == "http://x/A"
    assert robot.parse_term('"viral disease"@en') == "viral disease"
    assert robot.parse_term('"true"^^<http://www.w3.org/2001/XMLSchema#boolean>') is True
    assert robot.parse_term('"12"^^<http://www.w3.org/2001/XMLSchema#integer>') == 12
    assert robot.parse_term("12") == 12
    assert robot.parse_term("true") is True
    assert robot.parse_term("_:b0") == "_:b0"
    assert robot.parse_term("") is None
    assert robot.parse_term('"say \\"hi\\"\\tthere"') == 'say "hi"\tthere'


def test_read_tsv(tmp_path):
    p = tmp_path / "q.tsv"
    p.write_text('?c\t?label\t?dep\n<http://x/A>\t"a"@en\t\n<http://x/B>\t"b"@en\t"true"^^<http://www.w3.org/2001/XMLSchema#boolean>\n')
    rows = robot.read_tsv(p)
    assert rows == [{"c": "http://x/A", "label": "a", "dep": None}, {"c": "http://x/B", "label": "b", "dep": True}]


def test_unsatisfiable_from_log():
    text = ("2026-11-17 04:19:50,005 ERROR org.obolibrary.robot.ReasonerHelper - There are 1 unsatisfiable classes in the ontology.\n"
            "2026-11-17 04:19:50,006 ERROR org.obolibrary.robot.ReasonerHelper -     unsatisfiable: http://example.org/toy/TOY_0006\n")
    assert robot.unsatisfiable_from_log(text) == ["http://example.org/toy/TOY_0006"]


def test_namespace():
    assert survey.namespace("http://purl.obolibrary.org/obo/MONDO_0000001") == "MONDO"
    assert survey.namespace("http://purl.obolibrary.org/obo/NCBITaxon_9606") == "NCBITaxon"
    assert survey.namespace("_:b0") == "anonymous"
    assert survey.namespace("http://example.org/other/OTH_0001") == "http://example.org/other/"


def test_classes_and_scopes():
    classes = survey.class_table(CLASS_ROWS + [{"c": t(1), "label": "c1 again", "dep": None}])
    counts = survey.class_counts(classes, OWN)
    assert counts["named"] == 11 and counts["deprecated"] == 1 and counts["live"] == 10
    assert counts["own_named"] == 10 and counts["own_live"] == 9
    assert counts["live_with_several_labels"] == 1
    sc = survey.scopes(classes, OWN)
    assert t(11) not in sc["own"] and "http://example.org/other/OTH_0001" not in sc["own"]


def test_parents_drop_thing_and_self():
    rows = INFERRED_ROWS + [{"c": t(1), "p": survey.OWL_THING}, {"c": t(2), "p": t(2)}]
    parents = survey.parents_map(rows)
    assert t(1) not in parents and parents[t(2)] == {t(1)}


def test_multiple_parents_and_depth():
    parents = survey.parents_map(INFERRED_ROWS)
    own = survey.scopes(survey.class_table(CLASS_ROWS), OWN)["own"]
    mp = survey.multiple_parents(parents, own)
    assert mp["classes_with_2plus_parents"] == 1 and mp["max_parents"] == 2
    depth = survey.depth_from_top(parents, own)
    assert [depth[t(n)] for n in (1, 2, 9, 4, 7, 10)] == [0, 1, 1, 2, 2, 2]
    longest = survey.longest_path_up(parents, own)
    assert longest[t(10)] == 3 and longest[t(9)] == 1 and longest[t(1)] == 0


def test_longest_path_survives_cycle():
    parents = {"a": {"b"}, "b": {"a", "c"}}
    out = survey.longest_path_up(parents, ["a", "b", "c"])
    assert out["c"] == 0 and out["b"] >= 1 and out["a"] >= 1


def test_pair_coverage_toy():
    parents = survey.parents_map(INFERRED_ROWS)
    children = survey.children_map(parents)
    own = survey.scopes(survey.class_table(CLASS_ROWS), OWN)["own"]
    summary, participating, per_axiom = survey.pair_coverage(AXIOMS, children, own)
    # T2 side {2,4,5,8,10} x T3 side {3,7} = 10; AllDisjoint {4,10} x {5}, {4,10} x {8}, {5} x {8} = 5.
    assert summary["entailed_disjoint_pairs"] == 15
    assert participating == {t(n) for n in (2, 3, 4, 5, 7, 8, 10)}
    assert summary["classes_own_partner"] == 0
    assert [a["pairs_in_scope_with_repeats"] for a in per_axiom] == [10, 5]
    dist = survey.operand_distance(AXIOMS, children, participating)
    assert survey.histogram(dist.values(), cap=5) == {"0": 5, "1": 2}


def test_pair_coverage_deduplicates_and_flags_overlap():
    # Two axioms entail the same pair; a class under both operands of one axiom is its own partner.
    children = {"A": {"x"}, "B": {"y", "x"}}
    axioms = [{"id": "1", "kind": "disjointWith", "operands": ["A", "B"]},
              {"id": "2", "kind": "disjointWith", "operands": ["x", "y"]},
              {"id": "3", "kind": "disjointWith", "operands": ["A", "_:anon"]}]
    summary, participating, per_axiom = survey.pair_coverage(axioms, children, {"A", "B", "x", "y"})
    # Axiom 1: {A, x} x {B, x, y}; axiom 2: {x} x {y} repeats x-y. Pairs of two different classes:
    # A-B, A-x, A-y, x-B, x-y; x with itself is counted apart.
    assert summary["entailed_disjoint_pairs"] == 5
    assert summary["classes_own_partner"] == 1
    assert per_axiom[0]["classes_under_two_operands"] == 1
    assert per_axiom[2]["anonymous_operands"] == 1 and per_axiom[2]["pairs_in_scope_with_repeats"] == 0
    assert summary["axioms_with_anonymous_operand"] == 1


def test_relation_table():
    sub = [{"c": t(9), "prop": "http://example.org/toy/located_in", "filler": "http://example.org/other/OTH_0001"},
           {"c": t(11), "prop": "http://example.org/toy/located_in", "filler": "http://example.org/other/OTH_0001"}]
    props = [{"p": "http://example.org/toy/located_in", "label": "located in"}]
    own = survey.scopes(survey.class_table(CLASS_ROWS), OWN)["own"]
    rel = survey.relation_table(sub, [], props, own)
    assert rel == [{"property": "http://example.org/toy/located_in", "label": "located in", "subclass_some": 1,
                    "equivalent_some": 0, "subject_classes": 1, "filler_namespaces": {"http://example.org/other/": 1}}]


def test_add_equivalences_both_ways():
    out = survey.add_equivalences({"a": {"b"}}, [{"c": "a", "e": "c"}, {"c": "a", "e": "_:x"}])
    assert out["a"] == {"b", "c"} and out["c"] == {"a"}


def test_rdfxml_counts_toy():
    from src.ontology import rdfxml_counts
    c = rdfxml_counts.count(ROOT / "tests" / "fixtures" / "p6" / "toy.owl")
    assert c["classes"] == 11 and c["object_properties"] == 1 and c["deprecated_classes"] == 1
    assert (c["subClassOf_named_named"], c["subClassOf_named_anonymous"], c["subClassOf_anonymous_subject"]) == (8, 1, 0)
    assert (c["equivalentClass_named_named"], c["equivalentClass_named_anonymous"]) == (0, 1)
    assert (c["disjointWith"], c["AllDisjointClasses"], c["disjointUnionOf"]) == (1, 1, 0)
    assert c["imports"] == []
    assert (c["subClassOf_nested"], c["equivalentClass_nested"], c["disjointWith_nested"]) == (0, 0, 0)


def test_rdfxml_counts_both_alldisjoint_forms(tmp_path):
    from src.ontology import rdfxml_counts
    p = tmp_path / "a.owl"
    p.write_text('<?xml version="1.0"?>\n<rdf:RDF xmlns:owl="http://www.w3.org/2002/07/owl#" '
                 'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
                 '<owl:Ontology rdf:about="http://x/o"><owl:imports rdf:resource="http://x/i"/></owl:Ontology>\n'
                 '<owl:AllDisjointClasses><owl:members rdf:parseType="Collection">'
                 '<rdf:Description rdf:about="http://x/A"/><rdf:Description rdf:about="http://x/B"/></owl:members></owl:AllDisjointClasses>\n'
                 '<rdf:Description><rdf:type rdf:resource="http://www.w3.org/2002/07/owl#AllDisjointClasses"/></rdf:Description>\n'
                 '<owl:Restriction><owl:disjointWith rdf:resource="http://x/C"/><owl:onProperty rdf:resource="http://x/p"/>'
                 '<owl:someValuesFrom><owl:Restriction><owl:disjointWith rdf:resource="http://x/D"/></owl:Restriction>'
                 '</owl:someValuesFrom></owl:Restriction>\n'
                 '</rdf:RDF>\n')
    c = rdfxml_counts.count(p)
    assert c["disjointWith_nested"] == 1 and c["disjointWith_anonymous_subject"] == 1
    assert c["AllDisjointClasses"] == 2 and c["imports"] == ["http://x/i"] and c["classes"] == 0
