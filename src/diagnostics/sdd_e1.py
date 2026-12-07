"""Harness for finding E1 (assignment-ordering bug in the upstream semantic loss). Used by V3 and V4.

Calls the upstream ConstraintManager (third_party/loco-llm/utils/constraints.py, unmodified) and
compares its sl() with two brute-force references computed by src/wmc.py:

  R1 (code formula): the Boolean formula that upstream grounded_constraint builds (L44 to 83): the
     literal signs are applied to the fact variables before every clause, and a ground label fixes
     the fact variable to that label. Evaluated by variable index, so a mismatch against R1 can only
     come from how sl() reads the models (L114 to 124).
  R2 (paper formula): our reading of the paper (Eqs. NEG, IMP, F-IMP, SUPER): the implication is over
     the signed literals, and each negation clause is an XOR of the unsigned fact variable with the
     variable of its negated statement. Grounding is applied exactly as upstream does it, so the
     double grounding of C11 is not counted as a formula difference.

Variable numbering (upstream sl() concatenates p1, p2, p1_not, p2_not in this order, L103 to 106):
  1 antecedent fact, 2 consequent fact, 3 negated antecedent statement, 4 negated consequent statement.
"""
import platform
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import torch

from src import wmc as W

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "third_party" / "loco-llm"
UPSTREAM_COMMIT = "e3fe10231a7a80308a4924050fb9c5eb6608f4fe"
EPS = 1e-10  # upstream utils/constraints.py L6; used in the references too, so C3 is not a mismatch

N_VARS = {"implication": 2, "negation": 4, "all": 4}
VAR_NAMES = {1: "antecedent", 2: "consequent", 3: "neg_antecedent_statement", 4: "neg_consequent_statement"}
TYPES = ("implication", "negation", "all")
SIGNS = tuple(product((0, 1), repeat=2))
GROUNDINGS = (None,) + tuple(product((-1, 0, 1), repeat=2))
FIXED_P = {2: [0.9, 0.2], 4: [0.9, 0.2, 0.7, 0.4]}  # distinct entries, so a swap is visible (Appendix A)
GRAD_TOL = 1e-12


def load_upstream():
    """Return the upstream ConstraintManager class (imports torch and pysdd)."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from utils.constraints import ConstraintManager, EPS as upstream_eps
    assert upstream_eps == EPS, f"upstream EPS changed: {upstream_eps}"
    return ConstraintManager


def environment():
    return {
        "python": platform.python_version(),
        "pysdd": version("pysdd"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "machine": platform.machine(),
        "upstream_commit": UPSTREAM_COMMIT,
    }


def case_id(ctype, signs, grounding):
    g = "none" if grounding is None else "".join("x" if v == -1 else str(v) for v in grounding)
    return f"{ctype}-s{signs[0]}{signs[1]}-g{g}"


def grid():
    """All (type, signs, grounding) cases: 3 types x 4 sign pairs x (None + 9 grounding pairs)."""
    for ctype in TYPES:
        for signs in SIGNS:
            for grounding in GROUNDINGS:
                yield ctype, signs, grounding


def probe_vectors(n, n_random=3, seed=1337):
    """The fixed vector of Appendix A plus n_random vectors drawn uniformly from [0.05, 0.95]."""
    rng = np.random.default_rng(seed)
    return [list(FIXED_P[n])] + [[float(x) for x in rng.uniform(0.05, 0.95, n)] for _ in range(n_random)]


# ---- References -------------------------------------------------------------------------------

def _lit(z, var, sign):
    return z[var] == 1 if sign == 1 else z[var] == 0


def _grounded(z, grounding):
    """Upstream L67 to 82: a label of 0 or 1 fixes the fact variable to that value; -1 does nothing."""
    if grounding is None:
        return True
    ga, gb = grounding
    return (ga not in (0, 1) or z[1] == ga) and (gb not in (0, 1) or z[2] == gb)


def code_predicate(ctype, signs, grounding):
    """R1: mirror of upstream grounded_constraint, evaluated by variable index."""
    sa, sb = signs

    def pred(z):
        l1, l2 = _lit(z, 1, sa), _lit(z, 2, sb)
        imp = (not l1) or l2                                    # L26
        if ctype == "implication":
            f = imp
        else:
            n1, n2 = z[3] == 1, z[4] == 1
            neg = ((l1 or n1) and not (l1 and n1)) and ((l2 or n2) and not (l2 and n2))  # L34
            if ctype == "negation":
                f = neg
            elif ctype == "all":
                f = imp and neg and (l2 or not l1)              # L38 to 42 (inverse_implication L30)
            else:
                raise ValueError(ctype)
        return f and _grounded(z, grounding)

    return pred


def paper_predicate(ctype, signs, grounding):
    """R2: implication over signed literals; negation clauses as XOR on the unsigned fact variables."""
    sa, sb = signs

    def pred(z):
        l1, l2 = _lit(z, 1, sa), _lit(z, 2, sb)
        imp = (not l1) or l2
        if ctype == "implication":
            f = imp
        else:
            neg = (z[1] != z[3]) and (z[2] != z[4])
            if ctype == "negation":
                f = neg
            elif ctype == "all":
                f = imp and neg
            else:
                raise ValueError(ctype)
        return f and _grounded(z, grounding)

    return pred


REFERENCES = {"R1": code_predicate, "R2": paper_predicate}


def reference_loss(predicate, p, n):
    """-log(WMC + EPS) in float64, with its gradient with respect to each p_j."""
    leaves = [torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in p]
    w = W.wmc(predicate, leaves, n)
    if not torch.is_tensor(w):  # no satisfying assignment
        w = torch.tensor(float(w), dtype=torch.float64)
    loss = -torch.log(w + EPS)
    grads = [0.0] * n
    if loss.requires_grad:
        loss.backward()
        grads = [0.0 if leaf.grad is None else leaf.grad.item() for leaf in leaves]
    return loss.item(), grads


# ---- Upstream ---------------------------------------------------------------------------------

def generate_missing_assignments(d, keys):
    """Verbatim copy of the helper nested inside upstream sl() (utils/constraints.py L91 to 100)."""
    missing_keys = set(keys) - set(d.keys())
    new_dicts = []
    if not missing_keys: return [d]
    for combo in product([0, 1], repeat=len(missing_keys)):
        new_dict = d.copy()
        new_dict.update(dict(zip(missing_keys, combo)))
        new_dicts.append(new_dict)
    return new_dicts


def compile_upstream(cm, ctype, signs, grounding):
    """The SDD that upstream sl() enumerates for one sample (L114)."""
    return cm.grounded_constraint(literals=list(signs), ground_labels=grounding, constraint=ctype)


def upstream_models(cm, ctype, signs, grounding):
    """Raw .models() dicts and the fill-in that upstream sl() reads positionally (L114 to 117).

    Returns None when the formula is false: upstream .models() then raises ValueError.
    """
    formula = compile_upstream(cm, ctype, signs, grounding)
    if formula.is_false():
        return None
    raw = [dict(m) for m in formula.models()]
    keys = list(range(1, 5) if ctype in ("negation", "all") else range(1, 3))
    aug = []
    for m in raw:
        aug.extend(generate_missing_assignments(d=m, keys=keys))
    return raw, aug


def upstream_sl(cm, ctype, signs, grounding, p):
    """Upstream sl() for one sample, float64 inputs; returns (loss, gradient per p_j).

    sl() is dtype-agnostic (the mask is built with torch.Tensor, the probabilities keep their dtype),
    so float64 inputs remove float32 rounding from the comparison. Raises ValueError like upstream when
    the formula has no models.
    """
    n = N_VARS[ctype]
    leaves = [torch.tensor([[float(x)]], dtype=torch.float64, requires_grad=True) for x in p]
    kwargs = {"p1": leaves[0], "p2": leaves[1]}
    if n == 4:
        kwargs.update(p1_not=leaves[2], p2_not=leaves[3])
    loss = cm.sl(batch_symbols=[list(signs)],
                 batch_facts=None if grounding is None else [tuple(grounding)],
                 constraint=ctype, **kwargs)
    loss.backward()
    return loss.item(), [leaf.grad.item() for leaf in leaves]


def sdd_wmc(formula, p):
    """Weighted model count from pysdd's own WmcManager (independent of .models() and its key order)."""
    manager = formula.wmc(log_mode=False)
    for j, pj in enumerate(p, start=1):
        manager.set_literal_weight(j, pj)
        manager.set_literal_weight(-j, 1.0 - pj)
    return manager.propagate()


def losses_match(a, b, rel=1e-9, abs_tol=1e-12):
    return abs(a - b) <= abs_tol + rel * abs(b)


def push(grad):
    """Direction a gradient step moves p_j: '+' up (negative gradient), '-' down, '0' none."""
    if grad < -GRAD_TOL:
        return "+"
    if grad > GRAD_TOL:
        return "-"
    return "0"


def evaluate(cm, ctype, signs, grounding, vectors, models=None):
    """Upstream sl() versus R1 and R2 on each probability vector.

    `models` may pass a precomputed upstream_models() result. Returns a dict; when the formula is
    unsatisfiable, 'upstream_raises' is True and no comparison is made.
    """
    n = N_VARS[ctype]
    if models is None:
        models = upstream_models(cm, ctype, signs, grounding)
    out = {"upstream_raises": models is None, "vectors": []}
    preds = {name: make(ctype, signs, grounding) for name, make in REFERENCES.items()}
    for p in vectors:
        row = {"p": list(p)}
        for name, pred in preds.items():
            row[f"{name}_loss"], row[f"{name}_grad"] = reference_loss(pred, p, n)
        if models is not None:
            row["upstream_loss"], row["upstream_grad"] = upstream_sl(cm, ctype, signs, grounding, p)
            for name in preds:
                row[f"mismatch_{name}"] = not losses_match(row["upstream_loss"], row[f"{name}_loss"])
        out["vectors"].append(row)
    for name in preds:
        out[f"mismatch_{name}"] = None if models is None else any(r[f"mismatch_{name}"] for r in out["vectors"])
    return out
