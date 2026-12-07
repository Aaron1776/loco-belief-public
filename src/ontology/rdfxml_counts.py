"""Structural counts straight from an RDF/XML file with the stdlib XML parser (6.2).

robot query hands Jena the RDF of the ontology after the OWL API has parsed it, so its counts are
not independent of the OWL API. This module reads the raw file instead. It is a structural reading
of RDF/XML as the OWL API and Protege write it (one top-level element per subject, properties as
child elements), not a general RDF parser; the toy fixture test pins its behaviour.

Counted, per top-level subject element with rdf:about (named) or rdf:nodeID / no identifier (anonymous):
  classes                 top-level owl:Class elements with rdf:about (distinct IRIs)
  object_properties       top-level owl:ObjectProperty elements with rdf:about (distinct IRIs)
  subClassOf_*            rdfs:subClassOf children: named (rdf:resource) or anonymous (nested element)
  equivalentClass_*       owl:equivalentClass children, same split
  disjointWith            owl:disjointWith children
  disjointUnionOf         owl:disjointUnionOf children
  AllDisjointClasses      top-level owl:AllDisjointClasses elements, or top-level elements whose
                          rdf:type child points at owl:AllDisjointClasses
  imports                 owl:imports children of owl:Ontology
  deprecated_classes      named owl:Class elements with an owl:deprecated child whose text is true
Subjects whose element has no rdf:about are counted under *_anonymous_subject.
  *_nested                rdfs:subClassOf, owl:equivalentClass and owl:disjointWith elements deeper
                          than a direct child of a top-level element (inside a nested class
                          expression); counted apart, not in the columns above
"""
import xml.etree.ElementTree as ET
from collections import Counter

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
RDFS = "{http://www.w3.org/2000/01/rdf-schema#}"
OWL = "{http://www.w3.org/2002/07/owl#}"
ALL_DISJOINT = "http://www.w3.org/2002/07/owl#AllDisjointClasses"


def count(path):
    c = Counter()
    classes, props, deprecated = set(), set(), set()
    imports = []
    depth = 0
    nested_tags = {RDFS + "subClassOf": "subClassOf_nested", OWL + "equivalentClass": "equivalentClass_nested",
                   OWL + "disjointWith": "disjointWith_nested"}
    for event, el in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            depth += 1
            continue
        depth -= 1
        if depth > 2 and el.tag in nested_tags:
            c[nested_tags[el.tag]] += 1
        if depth != 1:  # only whole top-level subject elements (children of rdf:RDF) are examined
            continue
        about = el.get(RDF + "about")
        named = about is not None
        tag = el.tag
        if tag == OWL + "Class" and named:
            classes.add(about)
        if tag == OWL + "ObjectProperty" and named:
            props.add(about)
        if tag == OWL + "AllDisjointClasses":
            c["AllDisjointClasses"] += 1
        for ch in el:
            res = ch.get(RDF + "resource")
            if ch.tag == RDF + "type" and res == ALL_DISJOINT and tag != OWL + "AllDisjointClasses":
                c["AllDisjointClasses"] += 1
            elif ch.tag == OWL + "imports" and tag == OWL + "Ontology":
                imports.append(res)
            elif ch.tag in (RDFS + "subClassOf", OWL + "equivalentClass"):
                name = "subClassOf" if ch.tag == RDFS + "subClassOf" else "equivalentClass"
                if not named:
                    c[f"{name}_anonymous_subject"] += 1
                elif res is not None:
                    c[f"{name}_named_named"] += 1
                else:
                    c[f"{name}_named_anonymous"] += 1
            elif ch.tag == OWL + "disjointWith":
                c["disjointWith" if named else "disjointWith_anonymous_subject"] += 1
            elif ch.tag == OWL + "disjointUnionOf":
                c["disjointUnionOf"] += 1
            elif ch.tag == OWL + "deprecated" and tag == OWL + "Class" and named and (ch.text or "").strip().lower() == "true":
                deprecated.add(about)
        el.clear()
    out = dict(sorted(c.items()))
    out.update({"classes": len(classes), "object_properties": len(props), "deprecated_classes": len(deprecated),
                "imports": sorted(i for i in imports if i)})
    for k in ("subClassOf_named_named", "subClassOf_named_anonymous", "subClassOf_anonymous_subject",
              "equivalentClass_named_named", "equivalentClass_named_anonymous", "equivalentClass_anonymous_subject",
              "disjointWith", "disjointWith_anonymous_subject", "disjointUnionOf", "AllDisjointClasses",
              "subClassOf_nested", "equivalentClass_nested", "disjointWith_nested"):
        out.setdefault(k, 0)
    return out
