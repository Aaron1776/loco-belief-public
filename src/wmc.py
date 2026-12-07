"""Weighted model counting by brute-force enumeration, with explicit variable indexing.

Variables are numbered 1..n. An assignment is a dict {variable index: 0 or 1}, and every lookup is
by index, never by dictionary order (dictionary order is the cause of finding E1). Probabilities
are indexed so that p[j - 1] is the probability that variable j is true. The arithmetic is generic,
so p may hold Python floats or torch scalars (to take gradients).
"""
from itertools import product


def assignments(n):
    """Yield every assignment of n variables as {1: v1, ..., n: vn}."""
    for values in product((0, 1), repeat=n):
        yield {j + 1: v for j, v in enumerate(values)}


def weight(z, p):
    """Product over variables of p_j if z_j is 1, else 1 - p_j."""
    w = 1.0
    for j, v in z.items():
        w = w * (p[j - 1] if v else 1 - p[j - 1])
    return w


def wmc(predicate, p, n):
    """Weighted model count: sum of weight(z, p) over the assignments z that satisfy predicate."""
    total = 0.0
    for z in assignments(n):
        if predicate(z):
            total = total + weight(z, p)
    return total


def models(predicate, n):
    """Satisfying assignments as tuples (z_1, ..., z_n), in enumeration order."""
    return [tuple(z[j] for j in range(1, n + 1)) for z in assignments(n) if predicate(z)]


def complete_by_index(model, n):
    """Expand a partial model {var: value} to all full tuples (z_1, ..., z_n), keyed by index."""
    missing = [j for j in range(1, n + 1) if j not in model]
    out = []
    for combo in product((0, 1), repeat=len(missing)):
        full = dict(model)
        full.update(zip(missing, combo))
        out.append(tuple(full[j] for j in range(1, n + 1)))
    return out
