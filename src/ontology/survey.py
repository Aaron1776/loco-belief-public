"""Axiom survey analysis (plan 6.2), pure Python on the SPARQL TSVs of src/ontology/queries.

Definitions used in every table (fixed before the survey ran):
  named class     an IRI typed owl:Class (classes.rq)
  live            named and not owl:deprecated true
  own             live and the IRI starts with the ontology's own prefix (DOID_, MONDO_)
  hierarchy       named-to-named rdfs:subClassOf edges; "asserted" from the released file,
                  "inferred" from the ELK-reasoned file written by robot reason with
                  --remove-redundant-subclass-axioms true (direct edges); owl:Thing is dropped
  depth           shortest number of inferred edges from a top class (a named class with no named
                  parent) down to the class
  longest path    longest number of inferred edges from the class up to a top class
  disjointness axiom  one owl:disjointWith triple, one owl:AllDisjointClasses node, or one
                  owl:disjointUnionOf (its members are pairwise disjoint)
  entailed-disjoint pair  an unordered pair {X, Y} of classes in scope with X under one named
                  operand and Y under another named operand of the same disjointness axiom
                  (descendants in the inferred hierarchy, the operand itself included). This is a
                  lower bound on the disjoint pairs the ontology entails; every pair used for a
                  label in 6.4 is checked separately by the reasoner (probe classes)
  operand distance  shortest number of inferred edges from a named operand down to the class
"""
import re
from collections import Counter, defaultdict, deque

OWL_THING = "http://www.w3.org/2002/07/owl#Thing"
OWL_NOTHING = "http://www.w3.org/2002/07/owl#Nothing"
_OBO_NS = re.compile(r"^http://purl\.obolibrary\.org/obo/([A-Za-z][A-Za-z0-9]*)_")
_BASE = re.compile(r"^(.*[/#])[^/#]*$")


def namespace(iri):
    """OBO prefix (MONDO, DOID, UBERON, ...) for OBO class IRIs; 'anonymous' for blank nodes; else the IRI base."""
    if iri is None:
        return None
    if iri.startswith("_:"):
        return "anonymous"
    m = _OBO_NS.match(iri)
    if m:
        return m.group(1)
    m = _BASE.match(iri)
    return m.group(1) if m else iri


def _true(v):
    return v is True or (isinstance(v, str) and v.strip().lower() == "true") or v == 1


def class_table(rows):
    """classes.rq rows to {iri: {'labels': set, 'deprecated': bool}}."""
    out = {}
    for r in rows:
        c = r["c"]
        entry = out.setdefault(c, {"labels": set(), "deprecated": False})
        if r.get("label") is not None:
            entry["labels"].add(r["label"])
        if _true(r.get("dep")):
            entry["deprecated"] = True
    return out


def scopes(classes, own_prefix):
    live = {c for c, e in classes.items() if not e["deprecated"]}
    own = {c for c in live if c.startswith(own_prefix)}
    return {"all": live, "own": own}


def class_counts(classes, own_prefix):
    sc = scopes(classes, own_prefix)
    own_named = {c for c in classes if c.startswith(own_prefix)}
    ns = Counter(namespace(c) for c in sc["all"])
    return {
        "named": len(classes),
        "deprecated": sum(e["deprecated"] for e in classes.values()),
        "live": len(sc["all"]),
        "live_with_label": sum(1 for c in sc["all"] if classes[c]["labels"]),
        "live_with_several_labels": sum(1 for c in sc["all"] if len(classes[c]["labels"]) > 1),
        "own_named": len(own_named),
        "own_deprecated": sum(classes[c]["deprecated"] for c in own_named),
        "own_live": len(sc["own"]),
        "own_live_with_label": sum(1 for c in sc["own"] if classes[c]["labels"]),
        "live_by_namespace": dict(ns.most_common()),
    }


def parents_map(rows, child_key="c", parent_key="p"):
    """Named subclass rows to {child: set(parents)}, dropping owl:Thing, owl:Nothing and self loops."""
    parents = defaultdict(set)
    for r in rows:
        c, p = r[child_key], r[parent_key]
        if c is None or p is None or c == p or p in (OWL_THING, OWL_NOTHING) or c == OWL_NOTHING:
            continue
        parents[c].add(p)
    return dict(parents)


def children_map(parents):
    children = defaultdict(set)
    for c, ps in parents.items():
        for p in ps:
            children[p].add(c)
    return dict(children)


def add_equivalences(parents, equivalent_rows):
    """Named-to-named equivalences become edges both ways, so descendants follow them."""
    out = {c: set(ps) for c, ps in parents.items()}
    for r in equivalent_rows:
        a, b = r["c"], r["e"]
        if a and b and not a.startswith("_:") and not b.startswith("_:") and a != b:
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)
    return out


def multiple_parents(parents, scope):
    """Classes in scope with two or more named parents, and the histogram of parent counts in scope."""
    hist = Counter(len(parents.get(c, ())) for c in scope)
    return {"classes_with_2plus_parents": sum(n for k, n in hist.items() if k >= 2),
            "max_parents": max(hist) if hist else 0,
            "parent_count_histogram": {str(k): hist[k] for k in sorted(hist)}}


def descendants(node, children):
    """The node and every class below it (iterative, cycle safe)."""
    seen = {node}
    stack = [node]
    while stack:
        n = stack.pop()
        for ch in children.get(n, ()):
            if ch not in seen:
                seen.add(ch)
                stack.append(ch)
    return seen


def depth_from_top(parents, nodes):
    """Shortest distance from a top class (no named parent) down to each node, over parents edges."""
    children = children_map(parents)
    every = set(nodes) | set(parents) | set(children)
    tops = [n for n in every if not parents.get(n)]
    depth = {t: 0 for t in tops}
    queue = deque(tops)
    while queue:
        n = queue.popleft()
        for ch in children.get(n, ()):
            if ch not in depth:
                depth[ch] = depth[n] + 1
                queue.append(ch)
    return depth


def longest_path_up(parents, nodes):
    """Longest number of edges from each node up to a top class; a cycle edge counts as a stop."""
    memo = {}
    for start in nodes:
        if start in memo:
            continue
        # Iterative post-order DFS.
        stack = [(start, iter(sorted(parents.get(start, ()))))]
        on_path = {start}
        best = {start: 0}
        while stack:
            n, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                on_path.discard(n)
                memo[n] = best[n]
                if stack:
                    parent_frame = stack[-1][0]
                    best[parent_frame] = max(best[parent_frame], memo[n] + 1)
                continue
            if nxt in memo:
                best[n] = max(best[n], memo[nxt] + 1)
            elif nxt in on_path:
                continue
            else:
                on_path.add(nxt)
                best[nxt] = 0
                stack.append((nxt, iter(sorted(parents.get(nxt, ())))))
    return {n: memo[n] for n in nodes}


def histogram(values, cap=None):
    h = Counter(values)
    if cap is not None:
        capped = Counter()
        for k, n in h.items():
            capped[k if k < cap else cap] += n
        h = capped
    return {(f"{k}+" if cap is not None and k == cap else str(k)): h[k] for k in sorted(h)}


def disjoint_axioms(pairwise_rows, all_rows, union_rows):
    """Parsed RDF disjointness into axiom records {id, kind, operands[, union_of]}."""
    axioms = []
    for r in pairwise_rows:
        axioms.append({"id": f"disjointWith:{r['a']}|{r['b']}", "kind": "disjointWith", "operands": [r["a"], r["b"]]})
    groups = defaultdict(list)
    for r in all_rows:
        groups[r["ax"]].append(r["m"])
    for ax, members in groups.items():
        axioms.append({"id": f"AllDisjointClasses:{ax}", "kind": "AllDisjointClasses", "operands": members})
    unions = defaultdict(list)
    for r in union_rows:
        unions[r["c"]].append(r["m"])
    for c, members in unions.items():
        axioms.append({"id": f"disjointUnionOf:{c}", "kind": "disjointUnionOf", "operands": members, "union_of": c})
    return axioms


def _bits(indices, n):
    ba = bytearray((n + 7) // 8)
    for i in indices:
        ba[i >> 3] |= 1 << (i & 7)
    return int.from_bytes(ba, "little")


def pair_coverage(axioms, children, scope):
    """Entailed-disjoint pairs within scope through the given axioms (see module docstring).

    Returns (summary, participating set, per-axiom rows)."""
    order = sorted(scope)
    index = {c: i for i, c in enumerate(order)}
    n = len(order)
    partners = defaultdict(int)
    per_axiom = []
    desc_cache = {}
    for ax in axioms:
        named = [o for o in ax["operands"] if o is not None and not o.startswith("_:")]
        anon = len(ax["operands"]) - len(named)
        sets = []
        for o in named:
            if o not in desc_cache:
                desc_cache[o] = descendants(o, children)
            sets.append({index[d] for d in desc_cache[o] if d in index})
        bitsets = [_bits(s, n) for s in sets]
        pairs = 0
        overlap = set()
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                pairs += len(sets[i]) * len(sets[j])
                overlap |= sets[i] & sets[j]
                for x in sets[i]:
                    partners[x] |= bitsets[j]
                for y in sets[j]:
                    partners[y] |= bitsets[i]
        per_axiom.append({
            "id": ax["id"], "kind": ax["kind"],
            "operands": named, "anonymous_operands": anon,
            "operand_descendants_in_scope": [len(s) for s in sets],
            "pairs_in_scope_with_repeats": pairs,
            "classes_under_two_operands": len(overlap),
        })
    participating = {order[i] for i, b in partners.items() if b}
    # A class under two disjoint operands is its own partner; such classes are unsatisfiable.
    self_partner = sum(1 for i, b in partners.items() if (b >> i) & 1)
    # Unordered pairs of two different classes.
    unique_pairs = (sum(b.bit_count() for b in partners.values()) - self_partner) // 2
    summary = {
        "axioms": len(axioms),
        "axioms_with_2plus_named_operands": sum(1 for a in per_axiom if len(a["operands"]) >= 2),
        "axioms_with_anonymous_operand": sum(1 for a in per_axiom if a["anonymous_operands"]),
        "axioms_with_pairs_in_scope": sum(1 for a in per_axiom if a["pairs_in_scope_with_repeats"]),
        "entailed_disjoint_pairs": unique_pairs,
        "classes_in_a_disjoint_pair": len(participating),
        "classes_own_partner": self_partner,
    }
    return summary, participating, per_axiom


def operand_distance(axioms, children, nodes):
    """Shortest number of inferred edges from any named disjointness operand down to each node."""
    sources = {o for ax in axioms for o in ax["operands"] if o is not None and not o.startswith("_:")}
    dist = {s: 0 for s in sources}
    queue = deque(sources)
    while queue:
        x = queue.popleft()
        for ch in children.get(x, ()):
            if ch not in dist:
                dist[ch] = dist[x] + 1
                queue.append(ch)
    return {n: dist[n] for n in nodes if n in dist}


def relation_table(sub_rows, eq_rows, prop_rows, scope):
    """Per object property: axioms using it in SubClassOf (some) and inside equivalences, subject
    classes in scope, and filler namespaces."""
    labels = defaultdict(set)
    for r in prop_rows:
        if r.get("label") is not None:
            labels[r["p"]].add(r["label"])
    stats = defaultdict(lambda: {"subclass_some": 0, "equivalent_some": 0, "subjects": set(), "fillers": Counter()})
    for kind, rows in (("subclass_some", sub_rows), ("equivalent_some", eq_rows)):
        for r in rows:
            if r["c"] not in scope:
                continue
            s = stats[r["prop"]]
            s[kind] += 1
            s["subjects"].add(r["c"])
            s["fillers"][namespace(r["filler"])] += 1
    out = []
    for prop, s in stats.items():
        out.append({
            "property": prop,
            "label": "; ".join(sorted(labels.get(prop, ()))),
            "subclass_some": s["subclass_some"],
            "equivalent_some": s["equivalent_some"],
            "subject_classes": len(s["subjects"]),
            "filler_namespaces": dict(s["fillers"].most_common(4)),
        })
    out.sort(key=lambda d: (-(d["subclass_some"] + d["equivalent_some"]), d["property"]))
    return out
