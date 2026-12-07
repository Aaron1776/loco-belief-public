"""P7 label-mass term of the semantic loss (D38 a, D39 a and b).

With m_j = P(label) + P(partner) under the full-vocabulary softmax and s_j the renormalized share, every
model's weight in the two-label vocabulary readout is the product over the n variable slots of
m_j s_j or m_j (1 - s_j): the log-space mixin (src/p5/log_wmc.py) completes every model to all n slots
by variable index, and grounding only conjoins a slot's fixed literal, so every slot appears in every
model. The count therefore factors as (product of m_j) x the renormalized count, and

  loss = renormalized log-space loss (Phase 5, super().sl() unchanged) + weight x sum over samples and
         slots of -log m_j

The mass mixin is placed first in the manager's MRO (LabelMassWeighted > LabelMassMixin > LogSpaceWmcMixin > IndexWmcMixin >
UnsignedNegationMixin > ConstraintManager). The slots are taken in upstream's order (p1, p2 and, for the
negation and all constraints, p1_not, p2_not; utils/constraints.py L104 to 106); each slot tensor must
carry loco_log_mass (src/p7/mass_readout.py), otherwise RuntimeError. The two parts of the last call are
kept in last_parts for the per-batch log. With grad_params set (smoke runs only, --log-grad-norm), the
gradient norms of the renormalized part, of the mass part and of the total over those parameters are
computed by part_grad_norms: one backward pass per part on the retained graph, with each parameter's .grad
saved before and restored after, so the gradients the trainer computes afterwards are unchanged. A backward
pass, not torch.autograd.grad: upstream QA prepares the 4-bit model with peft's
prepare_model_for_kbit_training (models/loco/model.py L265), which turns on reentrant gradient
checkpointing; the LoRA parameters are then reached only by the inner backward of each checkpoint segment,
and torch.autograd.grad(part, params, allow_unused=True) returns None for every one of them (7.1-gpu).
"""
import torch

from src.p7 import mass_readout as MR


def log_masses(tensors):
    """(B, n): the attached log label-pair masses of the slot tensors, in the given order."""
    out = []
    for j, t in enumerate(tensors):
        lm = MR.log_mass(t)
        if lm is None:
            raise RuntimeError(f"label-mass term: probability tensor {j} carries no {MR.MASS_ATTR} "
                               "(the label-mass readout attaches it; --label-mass-weight > 0 installs that readout)")
        out.append(lm)
    return torch.concat(out, dim=1)


def part_grad_norms(renorm, mass, weight, params):
    """Gradient norms over params of renorm, of mass and of renorm + weight x mass, by backward passes.

    Each part is back-propagated once with retain_graph=True into cleared .grad fields; the renormalized
    part's gradients are copied, the mass part's are read in place, and the total norm is
    sqrt(|g_r|^2 + 2 weight <g_r, g_m> + weight^2 |g_m|^2). Every parameter's .grad (None or the tensor it
    held, accumulated gradients included) is put back afterwards, also on an error. Reentrant checkpoint
    segments recompute their forward under the stashed random states (preserve_rng_state), so the global
    generators are left as they were. Sums in float64.
    """
    params = list(params)
    saved = [q.grad for q in params]
    try:
        for q in params:
            q.grad = None
        renorm.backward(retain_graph=True)
        g_r = [None if q.grad is None else q.grad.detach().clone() for q in params]
        for q in params:
            q.grad = None
        mass.backward(retain_graph=True)
        nr = nm = dot = 0.0
        for a, q in zip(g_r, params):
            b = q.grad
            if a is not None:
                nr += float((a.double() ** 2).sum())
            if b is not None:
                nm += float((b.double() ** 2).sum())
            if a is not None and b is not None:
                dot += float((a.double() * b.double()).sum())
    finally:
        for q, g in zip(params, saved):
            q.grad = g
    total = max(nr + 2.0 * weight * dot + weight * weight * nm, 0.0)
    return {"grad_norm_renormalized": nr ** 0.5, "grad_norm_mass": nm ** 0.5, "grad_norm_total": total ** 0.5}


class LabelMassMixin:
    """Adds weight x sum of -log m over samples and slots to the log-space semantic loss."""

    label_mass_weight = 1.0
    grad_params = None

    def sl(self, p1, p2, batch_symbols, batch_facts, constraint, p1_not=None, p2_not=None):
        renorm = super().sl(p1=p1, p2=p2, batch_symbols=batch_symbols, batch_facts=batch_facts, constraint=constraint,
                            p1_not=p1_not, p2_not=p2_not)
        cols = (p1, p2, p1_not, p2_not) if self.need_negations(constraint) else (p1, p2)
        mass = -log_masses(cols).sum()
        w = self.label_mass_weight
        loss = renorm + w * mass
        parts = {"sl_renormalized": float(renorm.detach()), "sl_mass": float(mass.detach()), "slots": int(len(cols) * p1.shape[0])}
        if self.grad_params:
            parts.update(part_grad_norms(renorm, mass, w, self.grad_params))
        self.last_parts = parts
        return loss


def constraint_manager_mixin(weight):
    """LabelMassMixin with the run's weight: a subclass named LabelMassWeighted (its own name, so the recorded MRO,
    which keeps class names only, shows two distinct classes; before the P7 chain it carried the base's name),
    so the class attribute is per run. It defines label_mass_weight only; the base alone defines sl."""
    if weight <= 0:
        raise ValueError("the label-mass mixin is for a weight above 0")
    return type("LabelMassWeighted", (LabelMassMixin,), {"label_mass_weight": float(weight), "__module__": __name__})
