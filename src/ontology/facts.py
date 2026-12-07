"""Candidate facts and samples for 6.3 from the 6.2 survey outputs (no reasoner calls here).

Reads the SPARQL TSVs that scripts/p6/survey.py wrote to data/work/p6/<key>/ and checks each one's
sha256 against the committed results/p6/survey/<key>/survey.json, so every sample traces to the
surveyed file.

Selection versions:
  v1 (first 6.3 review): subjects and operands are own-namespace live labelled classes; templates V1.
  v2 (fixes F-a, F-d, F-e, 2026-11-17 UTC): subjects, operands and chain nodes are
     own-namespace live classes that descend from the domain root (DOMAIN_ROOT) and whose label has
     no ", " (comma-qualified labels excluded); the root itself is excluded; relation facts whose
     filler label equals the subject label are excluded, and those whose filler label occurs inside
     the subject label are flagged (filler_in_subject); templates V2.
Relation fillers may be in any namespace but must be live and labelled.
"""
import hashlib
import json
import random
from pathlib import Path

from . import robot, survey, templates

WORK_FILES = ["released_classes", "elk_subclass_named", "elk_equivalent", "released_subclass_some",
              "released_object_properties", "released_disjoint_pairwise", "released_disjoint_all",
              "released_disjoint_union"]


class TraceError(RuntimeError):
    pass


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OntologyData:
    def __init__(self, repo, key, check_trace=True, selection="v2"):
        self.key = key
        self.selection = selection
        self.template_version = 1 if selection == "v1" else 2
        work = Path(repo) / "data" / "work" / "p6" / key
        rec = json.loads((Path(repo) / "results" / "p6" / "survey" / key / "survey.json").read_text())
        self.survey_code_hash = rec.get("code_git_hash")
        self.own_prefix = rec["own_prefix"]
        self.trace = {}
        rows = {}
        for name in WORK_FILES:
            path = work / f"{name}.tsv"
            digest = _sha(path)
            expected = rec["query_outputs"][name]["sha256"]
            if check_trace and digest != expected:
                raise TraceError(f"{path} sha256 {digest} differs from survey.json {expected}")
            self.trace[name] = digest
            rows[name] = robot.read_tsv(path)
        self.classes = survey.class_table(rows["released_classes"])
        self.own = survey.scopes(self.classes, self.own_prefix)["own"]
        self.live = survey.scopes(self.classes, self.own_prefix)["all"]
        self.parents = survey.add_equivalences(survey.parents_map(rows["elk_subclass_named"]), rows["elk_equivalent"])
        self.children = survey.children_map(self.parents)
        self.axioms = survey.disjoint_axioms(rows["released_disjoint_pairwise"], rows["released_disjoint_all"],
                                             rows["released_disjoint_union"])
        self.some_rows = rows["released_subclass_some"]
        self._desc = {}
        self._set_eligible()

    def _set_eligible(self):
        labelled = {c for c in self.own if self.label(c)}
        self.selection_counts = {"own_live_labelled": len(labelled)}
        if self.selection == "v1":
            self.eligible = labelled
            return
        root = templates.DOMAIN_ROOT[self.key]
        under = set(survey.descendants(root, self.children)) - {root}
        domain = labelled & under
        self.eligible = {c for c in domain if ", " not in self.label(c)}
        self.domain_root = root
        self.selection_counts.update({"excluded_outside_domain_root": len(labelled - under - {root}),
                                      "excluded_root": int(root in labelled),
                                      "excluded_comma_label": len(domain) - len(self.eligible),
                                      "eligible": len(self.eligible)})

    def label(self, iri):
        labels = sorted(self.classes.get(iri, {}).get("labels", ()))
        return labels[0] if labels else None

    def desc_own(self, iri):
        """Descendants of iri (itself included) that are eligible under the selection version."""
        if iri not in self._desc:
            self._desc[iri] = sorted(d for d in survey.descendants(iri, self.children) if d in self.eligible)
        return self._desc[iri]

    def path_up(self, x, target):
        """Shortest chain of inferred direct parents from x up to target (list of classes, x first)."""
        prev = {x: None}
        frontier = [x]
        while frontier:
            nxt = []
            for n in frontier:
                if n == target:
                    out = [n]
                    while prev[out[-1]] is not None:
                        out.append(prev[out[-1]])
                    return list(reversed(out))
                for p in sorted(self.parents.get(n, ())):
                    if p not in prev:
                        prev[p] = n
                        nxt.append(p)
            frontier = nxt
        return None

    # Candidate facts, each a dict with kind, x, y (IRIs), labels, text; sorted for determinism.

    def subclass_candidates(self):
        out = []
        for x in sorted(self.eligible):
            for y in sorted(self.parents.get(x, ())):
                if y in self.eligible:
                    out.append(self._fact("subclass", x, y))
        return out

    def disjoint_axioms_own(self):
        """Axioms with at least two named own live operands, each with its operand list."""
        out = []
        for ax in self.axioms:
            ops = [o for o in ax["operands"] if o in self.eligible]
            if len(ops) >= 2:
                out.append({**ax, "own_operands": ops})
        return sorted(out, key=lambda a: a["id"])

    def relation_candidates(self, kind):
        prop = templates.PROPERTIES[kind]
        seen, out = set(), []
        for r in sorted(self.some_rows, key=lambda r: (r["c"], r["filler"] or "")):
            x, f = r["c"], r["filler"]
            if r["prop"] != prop or x not in self.eligible or not f or f.startswith("_:") or f not in self.live:
                continue
            if not self.label(f) or (x, f) in seen:
                continue
            seen.add((x, f))
            if self.selection != "v1":
                if self.label(f).lower() == self.label(x).lower():
                    continue
                out.append(self._fact(kind, x, f, filler_in_subject=self.label(f).lower() in self.label(x).lower(),
                                      article_skipped=templates.article_skipped(kind, self.label(f))))
            else:
                out.append(self._fact(kind, x, f))
        return out

    def _fact(self, kind, x, y, **extra):
        return {"kind": kind, "x": x, "y": y, "x_label": self.label(x), "y_label": self.label(y),
                "text": templates.render(kind, self.label(x), self.label(y), self.template_version), **extra}


def sample_review(data, plan, seed, exclude=()):
    """A review sample: for each (kind, n) of the plan, n items; disjointness facts are drawn one axiom
    at a time (axioms without replacement, then an operand pair), the others uniformly. Items whose
    (kind, x, y) is in exclude (an earlier review) are not drawn; with an empty exclude the draw is
    the one of the first review."""
    rng = random.Random(seed)
    excl = {tuple(e) for e in exclude}
    items = []
    for kind, n in plan:
        if kind == "disjoint":
            axioms = data.disjoint_axioms_own()
            chosen = rng.sample(axioms, min(n, len(axioms)))
            while len(chosen) < n:
                chosen.append(rng.choice(axioms))
            for ax in chosen:
                for _ in range(100):
                    a, b = rng.sample(ax["own_operands"], 2)
                    if ("disjoint", a, b) not in excl and ("disjoint", b, a) not in excl:
                        break
                items.append(data._fact("disjoint", a, b, axiom=ax["id"], axiom_kind=ax["kind"]))
                excl.add(("disjoint", a, b))
        else:
            cands = data.subclass_candidates() if kind == "subclass" else data.relation_candidates(kind)
            cands = [f for f in cands if (f["kind"], f["x"], f["y"]) not in excl]
            for f in rng.sample(cands, n):
                items.append(f)
    for i, it in enumerate(items, 1):
        it["item"] = i
    return items


def sample_false_pilot(data, n, seed, max_share=0.25):
    """Entailed-false subclass conclusions "x is a kind of y" (x under operand A, y under operand B of
    one disjointness axiom), one axiom at a time without replacement while axioms remain; no axiom
    supplies more than max_share of the items (D33 iv). Each item carries its premises."""
    rng = random.Random(seed)
    axioms = [a for a in data.disjoint_axioms_own()]
    cap = max(1, int(n * max_share))
    order = rng.sample(axioms, len(axioms))
    used = {}
    items = []
    i = 0
    while len(items) < n:
        ax = order[i % len(order)]
        i += 1
        if used.get(ax["id"], 0) >= cap:
            if all(used.get(a["id"], 0) >= cap for a in order):
                raise RuntimeError("not enough axioms for the cap")
            continue
        a, b = rng.sample(ax["own_operands"], 2)
        x = rng.choice(data.desc_own(a))
        y = rng.choice(data.desc_own(b))
        px, py = data.path_up(x, a), data.path_up(y, b)
        v = data.template_version
        premises = [templates.render("subclass", data.label(u), data.label(w), v) for u, w in zip(px, px[1:])]
        premises += [templates.render("subclass", data.label(u), data.label(w), v) for u, w in zip(py, py[1:])]
        premises.append(templates.render("disjoint", data.label(a), data.label(b), v))
        used[ax["id"]] = used.get(ax["id"], 0) + 1
        items.append(data._fact("subclass", x, y, label="false", axiom=ax["id"], axiom_kind=ax["kind"],
                                operand_x=a, operand_x_label=data.label(a), operand_y=b, operand_y_label=data.label(b),
                                depth_x=len(px) - 1, depth_y=len(py) - 1, premises=premises))
    for k, it in enumerate(items, 1):
        it["item"] = k
    return items
