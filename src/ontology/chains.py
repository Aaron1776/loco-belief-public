"""6.4 chain generation (approach approved 2026-11-17 UTC; D33, D34).

Conclusions are subclass sentences "x is a kind of y" in both polarities. Every node of a chain is
eligible under selection v2 (src/ontology/facts.py: own namespace, live, under the disease root,
root excluded, no comma-qualified label). Distances are numbers of edges in the inferred direct
hierarchy (ELK, equivalences both ways).

  true chain, depth d   premises x0 kind of x1, ..., x_d kind of x_{d+1} (d+1 premises), conclusion
                        "x0 is a kind of x_{d+1}", label true; the shortest inferred path from x0 to
                        x_{d+1} has exactly d+1 edges, and one such shortest path runs through eligible
                        classes only (that path is the premise list)
  false chain, depth d  premises: a path of p edges from x0 up to operand A, a path of q edges from y0
                        up to operand B, and "no disease is both A and B" (d+1 premises), p + q = d;
                        conclusion "x0 is a kind of y0", label false; both paths shortest in the full
                        hierarchy and eligible throughout
False chains are stratified by disjointness axiom: the per-axiom quota is filled round robin over the
axioms in a seeded order, no axiom above max_share of a depth's false chains (D33 iv); the exact number
of available (x0, y0) per axiom and depth is computed first, so infeasibility is reported, never worked
around. Conclusions are unique by (x, y) across the whole set.
"""
import random
from collections import defaultdict, deque

from . import templates


def bfs(start, nbrs, allowed=None):
    """Shortest edge counts from start over nbrs (dict node -> iterable); allowed restricts the nodes
    entered (start always entered)."""
    dist = {start: 0}
    q = deque([start])
    while q:
        n = q.popleft()
        for m in nbrs.get(n, ()):
            if m not in dist and (allowed is None or m in allowed):
                dist[m] = dist[n] + 1
                q.append(m)
    return dist


class ChainBuilder:
    def __init__(self, data):
        self.d = data
        self.eligible = data.eligible
        self._up_full, self._up_elig = {}, {}
        self._down = {}
        self._below = {}

    # Distances.
    def up_full(self, x):
        if x not in self._up_full:
            self._up_full[x] = bfs(x, self.d.parents)
        return self._up_full[x]

    def up_elig(self, x):
        if x not in self._up_elig:
            self._up_elig[x] = bfs(x, self.d.parents, self.eligible)
        return self._up_elig[x]

    def down(self, a):
        """(full, eligible-only) downward distances from operand a."""
        if a not in self._down:
            self._down[a] = (bfs(a, self.d.children), bfs(a, self.d.children, self.eligible))
        return self._down[a]

    def at_distance_below(self, a, p):
        if (a, p) not in self._below:
            full, elig = self.down(a)
            self._below[(a, p)] = sorted(x for x, k in elig.items() if k == p and full.get(x) == p and x in self.eligible)
        return self._below[(a, p)]

    # Paths (random among the shortest eligible ones).
    def path_up_to(self, x, y, rng):
        """A shortest eligible path from x up to y; None if no eligible path is also shortest overall."""
        full = self.up_full(x).get(y)
        if full is None or self.up_elig(x).get(y) != full:
            return None
        path = [x]
        while path[-1] != y:
            cur = path[-1]
            left = full - (len(path) - 1)
            nxt = sorted(p for p in self.d.parents.get(cur, ()) if p in self.eligible and self.up_elig(p).get(y) == left - 1)
            if not nxt:
                return None
            path.append(rng.choice(nxt))
        return path

    def label(self, iri):
        return self.d.label(iri)

    def subclass_statement(self, x, y):
        return {"kind": "subclass", "x": x, "y": y, "x_label": self.label(x), "y_label": self.label(y),
                "text": templates.render("subclass", self.label(x), self.label(y)), "label": "true"}

    def path_statements(self, path):
        return [self.subclass_statement(u, v) for u, v in zip(path, path[1:])]

    # True chains.
    def true_targets(self, x, d):
        up_f, up_e = self.up_full(x), self.up_elig(x)
        return sorted(y for y, k in up_f.items() if k == d + 1 and up_e.get(y) == k and y in self.eligible)

    def sample_true(self, depth, n, rng, used_pairs):
        subjects = sorted(self.eligible)
        rng.shuffle(subjects)
        out = []
        for x in subjects:
            if len(out) >= n:
                break
            targets = [y for y in self.true_targets(x, depth) if (x, y) not in used_pairs]
            if not targets:
                continue
            y = rng.choice(targets)
            path = self.path_up_to(x, y, rng)
            if path is None or len(path) != depth + 2:
                continue
            used_pairs.add((x, y))
            concl = self.subclass_statement(x, y)
            out.append({"polarity": "true", "label": "true", "depth": depth, "nodes": path,
                        "premises": self.path_statements(path), "conclusion": concl})
        return out

    # False chains.
    def axiom_availability(self, axiom, depth):
        """Exact number of ordered (x0, y0) per (A, B, p) for this axiom and depth."""
        avail = []
        ops = axiom["own_operands"]
        for a in ops:
            for b in ops:
                if a == b:
                    continue
                for p in range(depth + 1):
                    q = depth - p
                    nx, ny = len(self.at_distance_below(a, p)), len(self.at_distance_below(b, q))
                    if nx and ny:
                        avail.append((a, b, p, q, nx * ny))
        return avail

    def sample_false(self, depth, n, rng, used_pairs, max_share=0.25, axioms=None):
        axioms = axioms if axioms is not None else self.d.disjoint_axioms_own()
        cap = max(1, int(n * max_share))
        avail = {ax["id"]: self.axiom_availability(ax, depth) for ax in axioms}
        capacity = {ax["id"]: min(cap, sum(t[4] for t in avail[ax["id"]])) for ax in axioms}
        order = [ax for ax in axioms if capacity[ax["id"]] > 0]
        rng.shuffle(order)
        # Quotas, round robin over the axioms with capacity left.
        quota = defaultdict(int)
        left = n
        while left > 0:
            moved = False
            for ax in order:
                if left == 0:
                    break
                if quota[ax["id"]] < capacity[ax["id"]]:
                    quota[ax["id"]] += 1
                    left -= 1
                    moved = True
            if not moved:
                break
        feasible = sum(quota.values())
        out = []
        for ax in order:
            options = avail[ax["id"]]
            weights = [t[4] for t in options]
            got, tries = 0, 0
            while got < quota[ax["id"]] and tries < 200 * max(1, quota[ax["id"]]):
                tries += 1
                a, b, p, q, _ = rng.choices(options, weights=weights)[0]
                x = rng.choice(self.at_distance_below(a, p))
                y = rng.choice(self.at_distance_below(b, q))
                if (x, y) in used_pairs:
                    continue
                px = self.path_up_to(x, a, rng) if p else [x]
                py = self.path_up_to(y, b, rng) if q else [y]
                if px is None or py is None:
                    continue
                used_pairs.add((x, y))
                premises = self.path_statements(px) + self.path_statements(py)
                premises.append({"kind": "disjoint", "x": a, "y": b, "x_label": self.label(a), "y_label": self.label(b),
                                 "text": templates.render("disjoint", self.label(a), self.label(b)), "label": "true"})
                concl = self.subclass_statement(x, y)
                concl["label"] = "false"
                out.append({"polarity": "false", "label": "false", "depth": depth, "p": p, "q": q,
                            "nodes": px + py,
                            "axiom": {"id": ax["id"], "kind": ax["kind"],
                                      "operands": [{"iri": a, "label": self.label(a)}, {"iri": b, "label": self.label(b)}]},
                            "premises": premises, "conclusion": concl})
                got += 1
        stats = {"cap_per_axiom": cap, "axioms_with_availability": len(order),
                 "available_pairs_total": sum(sum(t[4] for t in avail[a["id"]]) for a in axioms),
                 "feasible_under_cap": feasible, "sampled": len(out),
                 "max_per_axiom": max((sum(1 for c in out if c["axiom"]["id"] == a) for a in quota), default=0)}
        return out, stats


def assemble(chains, key):
    """Number chains and statements (statements unique by text, ids in order of first appearance),
    check that no conclusion is also a premise, and return (chains, statements)."""
    statements, by_text = [], {}

    def sid(st, role, chain_id):
        if st["text"] not in by_text:
            by_text[st["text"]] = len(statements)
            statements.append({**st, "statement_id": f"{key}-s{len(statements) + 1:05d}", "premise_of": [], "conclusion_of": []})
        rec = statements[by_text[st["text"]]]
        if rec["label"] != st["label"]:
            raise ValueError(f"statement with two labels: {st['text']}")
        rec[role].append(chain_id)
        return rec["statement_id"]

    for i, c in enumerate(chains, 1):
        c["chain_id"] = f"{key}-c{i:05d}"
        for st in c["premises"]:
            st["statement_id"] = sid(st, "premise_of", c["chain_id"])
        c["conclusion"]["statement_id"] = sid(c["conclusion"], "conclusion_of", c["chain_id"])
        c["label_overlap"] = c["conclusion"]["y_label"].lower() in c["conclusion"]["x_label"].lower()
    clash = [s["statement_id"] for s in statements if s["premise_of"] and s["conclusion_of"]]
    if clash:
        raise ValueError(f"statements that are both premise and conclusion: {clash[:5]}")
    return chains, statements


def all_true_subset(chains, statements, target, rng):
    """Whole true chains, depth proportions kept (round robin over depths in a seeded order of chains),
    until adding the next chain would pass target distinct statements (all chains when they fit)."""
    true = [c for c in chains if c["polarity"] == "true"]
    by_depth = defaultdict(list)
    for c in true:
        by_depth[c["depth"]].append(c)
    for dpt in by_depth:
        rng.shuffle(by_depth[dpt])
    chosen, ids = [], set()
    pointers = {dpt: 0 for dpt in by_depth}
    progress = True
    while progress:
        progress = False
        for dpt in sorted(by_depth):
            if pointers[dpt] >= len(by_depth[dpt]):
                continue
            c = by_depth[dpt][pointers[dpt]]
            new = {s["statement_id"] for s in c["premises"]} | {c["conclusion"]["statement_id"]}
            if len(ids | new) > target:
                pointers[dpt] = len(by_depth[dpt])
                continue
            pointers[dpt] += 1
            chosen.append(c["chain_id"])
            ids |= new
            progress = True
    return chosen, sorted(ids)
