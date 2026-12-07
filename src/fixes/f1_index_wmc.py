"""F1: weighted model count with index-keyed assignment vectors (bug E1; verification V3, V4).

Upstream ConstraintManager.sl() (utils/constraints.py L85 to 128) asks pysdd for the models of the
grounded formula, fills in the variables a partial model leaves out, and then reads each model's
values positionally with list(model.values()) (L121). When pysdd returns a model that omits
variable 1, for example {2: 1}, the fill-in appends variable 1 after variable 2, so the dictionary
order is [2, 1] and the antecedent's probability is used in the consequent's place and the reverse.

The fix keeps every other step of sl() as released: the same grounded formula
(self.grounded_constraint), the same pysdd model enumeration in the same order, the same
clone / 1 - p / prod / sum arithmetic, the same EPS inside the log and the same batch sum. Only the
vector of each model is built by variable index: every partial model is completed over its missing
variables (src/wmc.complete_by_index, same enumeration order as upstream's fill-in) and read as
(z_1, ..., z_n). On every case where upstream reads the models in index order the result is
therefore the same number, bit for bit. A formula with no model raises ValueError from pysdd, as
upstream does (0 of 12,633 training constraints, V4).
"""
import torch

from src import wmc as W


class IndexWmcMixin:
    """Overrides sl() of upstream ConstraintManager (placed before it in the MRO)."""

    def sl(self, p1, p2, batch_symbols, batch_facts, constraint, p1_not=None, p2_not=None):
        from utils.constraints import EPS  # upstream L6

        need_negations = self.need_negations(constraint)
        n = 4 if need_negations else 2
        if need_negations:
            probabilities = torch.concat((p1, p2, p1_not, p2_not), dim=1)  # upstream L104
        else:
            probabilities = torch.concat((p1, p2), dim=1)  # upstream L106
        batch_loss = None
        for idx in range(probabilities.shape[0]):
            p = probabilities[idx]
            s = batch_symbols[idx]
            g = None if batch_facts is None else batch_facts[idx]
            models = [m for m in (self.grounded_constraint(literals=s, ground_labels=g, constraint=constraint)).models()]  # L114
            vectors = []
            for m in models:
                vectors.extend(W.complete_by_index(dict(m), n))
            if len(set(vectors)) != len(vectors):
                raise RuntimeError(f"F1: pysdd models overlap after completion ({constraint}, signs {s}, grounding {g})")
            p_truth = []
            for z in vectors:
                mask = ~torch.Tensor(list(z)).type(torch.bool)  # z is (z_1, ..., z_n), by index
                p_m = p.clone()
                p_m[mask] = 1 - p_m[mask]
                p_truth.append(p_m.prod())
            loss = -torch.log((torch.stack(p_truth).sum() + EPS)).unsqueeze(-1)
            if batch_loss is None:
                batch_loss = loss
            else:
                batch_loss = torch.concat((batch_loss, loss), dim=-1)
        return batch_loss.sum()


def constraint_manager_mixin():
    return IndexWmcMixin
