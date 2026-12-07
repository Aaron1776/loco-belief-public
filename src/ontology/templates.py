"""Hand-written verbalization templates for Phase 6 facts (6.3) and the 6.6 prompt formats.

Conditions (2026-11-17): each statement is one declarative sentence; label text is
inserted unchanged (no case change); no inserted word may change the class relation asserted. The
released BeliefBank facts are lowercase sentences ending in a period ("an ape is a human being."), so
no first-letter capitalization is applied either.

Revision after the 6.3 review (approved 2026-11-17 UTC, fixes F-b and F-c):
  disjoint      "nothing is both {x} and {y}." became "no disease is both {x} and {y}." (the first
                could be read as "no patient has both")
  has_location  "{x} is located in {y}." became "{x} is located in the {y}.", except when the anatomy
                label begins with a determiner or is taken as a proper noun (first character upper
                case); then no article is added (counted by article_skipped)
  in_taxon      dropped for Mondo (fix F-d)

Fact kinds:
  subclass      X SubClassOf Y (inferred direct parent)          "{x} is a kind of {y}."
  disjoint      DisjointClasses(A, B), both named operands        "no disease is both {x} and {y}."
  has_location  X SubClassOf (RO_0004026 disease has location some L)   "{x} is located in the {y}."
  has_symptom   X SubClassOf (RO_0002452 has symptom some S), DOID      "a symptom of {x} is {y}."
  in_taxon      X SubClassOf (RO_0002162 in taxon some T), Mondo        "{x} occurs in {y}."
"""
OBO = "http://purl.obolibrary.org/obo/"

# Versions reviewed in the first 6.3 review (verification 6.3), kept for the record.
TEMPLATES_V1 = {
    "subclass": "{x} is a kind of {y}.",
    "disjoint": "nothing is both {x} and {y}.",
    "has_location": "{x} is located in {y}.",
    "has_symptom": "a symptom of {x} is {y}.",
    "in_taxon": "{x} occurs in {y}.",
}

DETERMINERS = ("the ", "a ", "an ", "this ", "that ", "these ", "those ", "some ", "any ", "each ", "every ")
# The no-article form of a template whose slot {y} carries an article.
NO_ARTICLE = {"has_location": "{x} is located in {y}."}

TEMPLATES = {
    "subclass": "{x} is a kind of {y}.",
    "disjoint": "no disease is both {x} and {y}.",
    "has_location": "{x} is located in the {y}.",
    "has_symptom": "a symptom of {x} is {y}.",
    "in_taxon": "{x} occurs in {y}.",
}

PROPERTIES = {
    "has_location": OBO + "RO_0004026",
    "has_symptom": OBO + "RO_0002452",
    "in_taxon": OBO + "RO_0002162",
}

# Fact kinds reviewed per ontology file (6.3), with the number of items in the 50-fact review.
# Plan of the first review (verification 6.3).
REVIEW_PLAN = {
    "doid-merged": [("subclass", 20), ("disjoint", 10), ("has_location", 10), ("has_symptom", 10)],
    "mondo": [("subclass", 20), ("disjoint", 10), ("has_location", 10), ("in_taxon", 10)],
}

# Re-review after the template revision (2026-11-17 UTC): a fresh 20 per changed template
# and ontology; Mondo subclass added to check the selection fixes F-a and F-d.
REREVIEW_PLAN = {
    "doid-merged": [("disjoint", 20), ("has_location", 20)],
    "mondo": [("disjoint", 20), ("has_location", 20), ("subclass", 20)],
}

# Domain roots (fix F-a): subjects, operands and chain nodes descend from these.
DOMAIN_ROOT = {"doid": OBO + "DOID_4", "doid-merged": OBO + "DOID_4", "mondo": OBO + "MONDO_0000001"}

# Released prompt formats 0 and 1 (third_party/loco-llm/models/loco/prompts.py FORMATS[0], FORMATS[1]),
# copied verbatim for 6.6; tests/test_p6_templates.py compares them with the submodule when present.
PROMPT_FORMATS = {
    0: {"prompt": "You can answer only with \"true\" or \"false\". Is the fact true? Fact: {fact} Answer: ",
        "label": "true", "negative": "false"},
    1: {"prompt": "You can answer only with \"yes\" or \"no\". Is the fact true? Fact: {fact} Answer: ",
        "label": "yes", "negative": "no"},
}


class TemplateError(ValueError):
    pass


def article_skipped(kind, y_label):
    """True when the template's article before {y} is left out: the label begins with a determiner
    or its first character is upper case (taken as a proper noun)."""
    if kind not in NO_ARTICLE:
        return False
    return y_label.lower().startswith(DETERMINERS) or y_label[:1].isupper()


def render(kind, x_label, y_label, version=2):
    """One fact sentence; the labels appear in it unchanged. version=1 renders the templates of the
    first 6.3 review (TEMPLATES_V1, no article rule), to reproduce that sample."""
    if kind not in TEMPLATES:
        raise TemplateError(f"unknown fact kind {kind!r}")
    for lab in (x_label, y_label):
        if not lab or any(ch in lab for ch in "\t\n\r"):
            raise TemplateError(f"label not usable in a sentence: {lab!r}")
    if version == 1:
        tpl = TEMPLATES_V1[kind]
    else:
        tpl = NO_ARTICLE[kind] if article_skipped(kind, y_label) else TEMPLATES[kind]
    text = tpl.format(x=x_label, y=y_label)
    if x_label not in text or y_label not in text:
        raise TemplateError("label changed by the template")
    return text


def prompt(fmt, fact):
    return PROMPT_FORMATS[fmt]["prompt"].format(fact=fact)
