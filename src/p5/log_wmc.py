"""Phase 5 log-space model counting flag, --log-space-wmc (plan section 9; D29 c, D30).

Upstream ConstraintManager.sl() (utils/constraints.py L85 to 128) computes, per sample, the weighted
model count sum over models m of prod_j (p_j if z_j else 1 - p_j) and the loss -log(count + EPS)
with EPS = 1e-10, so a sample's loss is capped at -log(1e-10) = 23.0259 and 1 - p is formed in the
probability domain. F1 (src/fixes/f1_index_wmc.py) keeps that arithmetic and fixes the variable order.

This mixin keeps F1's steps up to the arithmetic: the same grounded formula
(self.grounded_constraint, so F6 still acts when it is on), the same pysdd model enumeration, every
partial model completed by variable index (src/wmc.complete_by_index, the order F1 uses), the same
overlap check, ValueError on a formula with no model. The arithmetic is in log space: per variable j
it takes log P(z_j = 1) and log P(z_j = 0) from the pair the renormalized readout attaches to each
probability tensor (src/p5/readout.py, attribute loco_log_pair), sums them per model, and takes
logsumexp over the models; the sample loss is minus that, with no EPS, and the batch loss is the sum
over samples as upstream's. There is no fallback: a probability tensor without the pair raises, so
the count is never formed from log(1 - p) silently. The driver allows the flag only with
--readout renormalized and --fix-f1 (src/p5/flags.check).

Placed first in the manager's MRO (LogSpaceWmcMixin > IndexWmcMixin > UnsignedNegationMixin >
ConstraintManager): its sl() replaces F1's, which is not called.
"""
import torch

from src import wmc as W
from src.p5 import readout as RD


def log_pairs(tensors):
    """Stack the attached pairs of (B, 1) tensors into (log P(true), log P(false)), each (B, n)."""
    lt, lf = [], []
    for j, t in enumerate(tensors):
        pair = RD.log_pair(t)
        if pair is None:
            raise RuntimeError(f"log-space model count: probability tensor {j} carries no {RD.PAIR_ATTR} "
                               "(the renormalized readout attaches it; --log-space-wmc requires --readout renormalized)")
        lt.append(pair[0])
        lf.append(pair[1])
    return torch.concat(lt, dim=1), torch.concat(lf, dim=1)


def log_count(log_true, log_false, vectors):
    """log of the weighted model count over the full assignments `vectors` (tuples z_1..z_n) for
    one sample: logsumexp over models of sum_j (log_true[j] if z_j else log_false[j])."""
    if not vectors:
        raise ValueError("log-space model count: no model")
    z = torch.tensor(vectors, dtype=torch.bool, device=log_true.device)  # M, n
    terms = torch.where(z, log_true.unsqueeze(0), log_false.unsqueeze(0)).sum(dim=-1)  # M
    return torch.logsumexp(terms, dim=0)


class LogSpaceWmcMixin:
    """Overrides sl() of the constraint manager (placed before the F1 and F6 mixins in the MRO)."""

    log_space_wmc = True

    def model_vectors(self, s, g, constraint, n):
        models = [m for m in (self.grounded_constraint(literals=s, ground_labels=g, constraint=constraint)).models()]
        vectors = []
        for m in models:
            vectors.extend(W.complete_by_index(dict(m), n))
        if len(set(vectors)) != len(vectors):
            raise RuntimeError(f"log-space count: pysdd models overlap after completion ({constraint}, signs {s}, grounding {g})")
        return vectors

    def sl(self, p1, p2, batch_symbols, batch_facts, constraint, p1_not=None, p2_not=None):
        need_negations = self.need_negations(constraint)
        n = 4 if need_negations else 2
        cols = (p1, p2, p1_not, p2_not) if need_negations else (p1, p2)  # upstream L104 to 106 order
        log_true, log_false = log_pairs(cols)
        batch_loss = None
        for idx in range(log_true.shape[0]):
            s = batch_symbols[idx]
            g = None if batch_facts is None else batch_facts[idx]
            vectors = self.model_vectors(s, g, constraint, n)
            loss = -log_count(log_true[idx], log_false[idx], vectors).unsqueeze(-1)
            if batch_loss is None:
                batch_loss = loss
            else:
                batch_loss = torch.concat((batch_loss, loss), dim=-1)
        return batch_loss.sum()


def constraint_manager_mixin():
    return LogSpaceWmcMixin
