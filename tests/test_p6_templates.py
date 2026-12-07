"""6.3 templates and samplers (src/ontology/templates.py, src/ontology/facts.py), pure Python."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ontology import facts, survey, templates  # noqa: E402

T = "http://example.org/toy/TOY_"


def t(n):
    return T + f"{n:04d}"


def test_render_keeps_labels_unchanged():
    assert templates.render("subclass", "viral pneumonia", "pneumonia") == "viral pneumonia is a kind of pneumonia."
    assert templates.render("disjoint", "cancer", "benign neoplasm") == "no disease is both cancer and benign neoplasm."
    assert templates.render("has_location", "pneumonia", "lung") == "pneumonia is located in the lung."
    # Version 1 (first 6.3 review) is reproducible.
    assert templates.render("disjoint", "cancer", "benign neoplasm", 1) == "nothing is both cancer and benign neoplasm."
    assert templates.render("has_location", "pneumonia", "lung", 1) == "pneumonia is located in lung."
    assert templates.render("has_symptom", "influenza", "fever") == "a symptom of influenza is fever."
    assert templates.render("in_taxon", "canine distemper", "Canis lupus familiaris") == "canine distemper occurs in Canis lupus familiaris."
    # Case is kept as in the label, including a leading capital or a gene symbol.
    assert templates.render("subclass", "MODY1", "Maturity-onset diabetes").startswith("MODY1 is")


def test_every_template_is_one_lowercase_sentence():
    for table in (templates.TEMPLATES, templates.TEMPLATES_V1, templates.NO_ARTICLE):
        for kind, tpl in table.items():
            text = tpl.format(x="xx", y="yy")
            assert text.endswith(".") and text.count(".") == 1
            assert text[0].islower()
            # An article in front of a label slot only where approved (F-c: anatomy label of has_location).
            if re.search(r"\b(a|an|the) \{[xy]\}", tpl):
                assert table is templates.TEMPLATES and kind == "has_location" and "the {y}" in tpl


def test_location_article_guard():
    assert templates.render("has_location", "x", "the heart") == "x is located in the heart."
    assert templates.render("has_location", "x", "Peyer's patch") == "x is located in Peyer's patch."
    assert templates.render("has_location", "x", "skin of body") == "x is located in the skin of body."
    assert templates.article_skipped("has_location", "Peyer's patch") and templates.article_skipped("has_location", "a b")
    assert not templates.article_skipped("has_location", "lung") and not templates.article_skipped("subclass", "The x")


def test_render_rejects_bad_labels():
    for bad in ("", "a\tb", "a\nb"):
        with pytest.raises(templates.TemplateError):
            templates.render("subclass", bad, "y")
    with pytest.raises(templates.TemplateError):
        templates.render("unknown", "x", "y")


def test_prompt_formats_equal_released():
    up = ROOT.parent / "Project_Code" / "third_party" / "loco-llm" / "models" / "loco" / "prompts.py"
    if not up.exists():
        up = ROOT / "third_party" / "loco-llm" / "models" / "loco" / "prompts.py"
    if not up.exists():
        pytest.skip("upstream submodule not checked out here")
    text = up.read_text()
    for fmt in (0, 1):
        p = templates.PROMPT_FORMATS[fmt]
        literal = p["prompt"].replace('"', '\\"')
        assert f'"prompt": "{literal}"' in text
        assert f'"label": "{p["label"]}"' in text and f'"negative": "{p["negative"]}"' in text
    assert templates.prompt(0, "an ape is a human being.") == (
        'You can answer only with "true" or "false". Is the fact true? Fact: an ape is a human being. Answer: ')


def fake_data(selection="v1"):
    """The toy hierarchy as an OntologyData without files (domain root TOY_0001 for v2)."""
    d = object.__new__(facts.OntologyData)
    d.key = "toy"
    d.selection = selection
    d.template_version = 1 if selection == "v1" else 2
    d.own_prefix = T
    rows = [{"c": t(n), "label": lab, "dep": None} for n, lab in
            [(1, "disease"), (2, "infectious disease"), (3, "genetic disease"), (4, "viral disease"),
             (5, "bacterial disease"), (7, "monogenic disease"), (8, "fungal disease"), (9, "pneumonia"),
             (10, "viral pneumonia"), (12, "pneumonia, dog")]]
    rows += [{"c": "http://example.org/other/OTH_0001", "label": "lung", "dep": None}]
    d.classes = survey.class_table(rows)
    sc = survey.scopes(d.classes, T)
    d.own, d.live = sc["own"], sc["all"]
    edges = [(2, 1), (3, 1), (4, 2), (5, 2), (8, 2), (7, 3), (9, 1), (10, 4), (10, 9), (12, 9)]
    d.parents = survey.parents_map([{"c": t(c), "p": t(p)} for c, p in edges])
    d.children = survey.children_map(d.parents)
    d.axioms = survey.disjoint_axioms([{"a": t(2), "b": t(3)}],
                                      [{"ax": "_:b1", "m": t(4)}, {"ax": "_:b1", "m": t(5)}, {"ax": "_:b1", "m": t(8)}], [])
    d.some_rows = [{"c": t(9), "prop": templates.PROPERTIES["has_location"], "filler": "http://example.org/other/OTH_0001"},
                   {"c": t(9), "prop": templates.PROPERTIES["has_location"], "filler": "http://example.org/other/OTH_0001"},
                   {"c": t(12), "prop": templates.PROPERTIES["has_location"], "filler": "http://example.org/other/OTH_0001"}]
    d._desc = {}
    templates.DOMAIN_ROOT.setdefault("toy", t(1))
    d._set_eligible()
    return d


def test_candidates():
    d = fake_data()
    sub = d.subclass_candidates()
    assert len(sub) == 10 and {"x": t(10), "y": t(9)}.items() <= next(f for f in sub if f["x"] == t(10) and f["y"] == t(9)).items()
    rel = d.relation_candidates("has_location")
    assert [f["text"] for f in rel] == ["pneumonia is located in lung.", "pneumonia, dog is located in lung."]  # duplicate row once
    assert [len(a["own_operands"]) for a in d.disjoint_axioms_own()] == [3, 2]


def test_path_up():
    d = fake_data()
    assert d.path_up(t(10), t(2)) == [t(10), t(4), t(2)]
    assert d.path_up(t(7), t(2)) is None


def test_review_sample_deterministic():
    d = fake_data()
    plan = [("subclass", 4), ("disjoint", 3), ("has_location", 1)]
    a = facts.sample_review(d, plan, 1337)
    b = facts.sample_review(fake_data(), plan, 1337)
    assert a == b and len(a) == 8 and [x["item"] for x in a] == list(range(1, 9))
    assert [x["kind"] for x in a] == ["subclass"] * 4 + ["disjoint"] * 3 + ["has_location"]
    assert all("axiom" in x for x in a if x["kind"] == "disjoint")


def test_false_pilot_cap_raises_when_too_few_axioms():
    d = fake_data()
    with pytest.raises(RuntimeError):
        facts.sample_false_pilot(d, 9, 1337)  # 2 axioms, cap 2 each: at most 4 items


def test_false_pilot_items():
    d = fake_data()
    pilot = facts.sample_false_pilot(d, 2, 7)  # two axioms, cap max(1, int(2 * 0.25)) = 1
    assert len(pilot) == 2
    by_axiom = {}
    for p in pilot:
        by_axiom[p["axiom"]] = by_axiom.get(p["axiom"], 0) + 1
        assert p["label"] == "false" and p["kind"] == "subclass"
        assert p["x"] in d.desc_own(p["operand_x"]) and p["y"] in d.desc_own(p["operand_y"])
        assert p["premises"][-1] == templates.render("disjoint", p["operand_x_label"], p["operand_y_label"], d.template_version)
        assert len(p["premises"]) == p["depth_x"] + p["depth_y"] + 1
        assert p["text"] == templates.render("subclass", p["x_label"], p["y_label"], d.template_version)
    assert max(by_axiom.values()) == 1 and len(by_axiom) == 2


def test_v2_selection():
    d = fake_data("v2")
    assert d.selection_counts == {"own_live_labelled": 10, "excluded_outside_domain_root": 0, "excluded_root": 1,
                                  "excluded_comma_label": 1, "eligible": 8}
    assert t(1) not in d.eligible and t(12) not in d.eligible
    sub = d.subclass_candidates()
    assert all(f["y"] != t(1) for f in sub) and len(sub) == 6  # edges among eligible classes only
    rel = d.relation_candidates("has_location")
    assert [(f["text"], f["filler_in_subject"]) for f in rel] == [("pneumonia is located in the lung.", False)]
    ax = d.disjoint_axioms_own()
    assert d.label(ax[0]["own_operands"][0]) and all(o in d.eligible for a in ax for o in a["own_operands"])


def test_v2_excludes_filler_equal_to_subject():
    d = fake_data("v2")
    d.classes["http://example.org/other/OTH_0002"] = {"labels": {"pneumonia"}, "deprecated": False}
    d.live.add("http://example.org/other/OTH_0002")
    d.some_rows.append({"c": t(9), "prop": templates.PROPERTIES["has_location"], "filler": "http://example.org/other/OTH_0002"})
    assert [f["y"] for f in d.relation_candidates("has_location")] == ["http://example.org/other/OTH_0001"]


def test_rereview_excludes_earlier_items():
    d = fake_data("v2")
    first = facts.sample_review(d, [("subclass", 3)], 1337)
    again = facts.sample_review(d, [("subclass", 2)], 1338, exclude=[(f["kind"], f["x"], f["y"]) for f in first])
    assert not {(f["x"], f["y"]) for f in first} & {(f["x"], f["y"]) for f in again}
