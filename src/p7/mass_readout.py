"""P7 readout carrier for the label-pair mass (D38 a, D39 b).

mass_target_probs is a drop-in for upstream gpt_get_target_probs with the operations of
src/p5/readout.renormalized_target_probs (same tokenization of prompts and labels, one forward with the
attention mask, F2's last_token_index, the logits of the label and of its partner label gathered there,
log_softmax over the two, exp), so p and the attached pair loco_log_pair equal that function's bit for
bit. It also attaches

  loco_log_mass   (B, 1): logsumexp of the two gathered logits minus logsumexp of all logits at the read
                  position, i.e. log m with m = P(label) + P(partner) under the full-vocabulary softmax

which the label-mass mixin (src/p7/mass_wmc.py) adds to the loss. Installed over the renormalized readout
only when --label-mass-weight is above 0 (src/p5/flags.py); it refuses any other bound function.
uninstall() puts back the function it replaced.
"""
import torch

from src.fixes import f2_masked_readout as F2
from src.p5 import readout as RD

UPSTREAM_ATTR = "gpt_get_target_probs"
MASS_ATTR = "loco_log_mass"


def mass_target_probs(model, tokenizer, inputs, targets, gpu_id):
    """Drop-in for upstream gpt_get_target_probs (same signature, same (B, 1) result shape)."""
    enc = tokenizer(inputs, padding=True, return_tensors="pt").to(gpu_id)  # B, L
    pmap = RD.partners()
    try:
        others = [pmap[t] for t in targets]
    except KeyError as e:
        raise ValueError(f"label-mass readout: no partner label for {e.args[0]!r}") from None
    label_ids = RD.first_label_ids(tokenizer, list(targets), gpu_id)
    other_ids = RD.first_label_ids(tokenizer, others, gpu_id)
    logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits  # B, L, D
    idx = F2.last_token_index(enc.attention_mask).to(logits.device)
    rows = torch.arange(logits.shape[0], device=logits.device)
    at = logits[rows, idx]  # B, D: logits at the last non-padding position
    pair = torch.stack((at.gather(1, label_ids.to(at.device).unsqueeze(-1)).squeeze(-1),
                        at.gather(1, other_ids.to(at.device).unsqueeze(-1)).squeeze(-1)), dim=-1)  # B, 2
    lp = pair.log_softmax(-1)
    lp_label, lp_other = lp[:, 0:1], lp[:, 1:2]
    p = lp_label.exp()
    setattr(p, RD.PAIR_ATTR, (lp_label, lp_other))
    log_mass = (torch.logsumexp(pair, dim=-1) - torch.logsumexp(at, dim=-1)).unsqueeze(-1)  # B, 1
    setattr(p, MASS_ATTR, log_mass)
    return p


def log_mass(p):
    """The attached log label-pair mass, or None."""
    return getattr(p, MASS_ATTR, None)


def install():
    """Rebind models.loco.model.gpt_get_target_probs to mass_target_probs; requires the renormalized
    readout to be bound (src/p5/readout.install('renormalized'))."""
    import models.loco.model as upstream_model

    current = getattr(upstream_model, UPSTREAM_ATTR)
    if current is not RD.renormalized_target_probs and current is not mass_target_probs:
        raise RuntimeError("the label-mass readout is installed over the renormalized readout; install it first")
    if current is not mass_target_probs:
        mass_target_probs.replaced = current
        setattr(upstream_model, UPSTREAM_ATTR, mass_target_probs)
    replaced = mass_target_probs.replaced
    return {"installed": True, "patched": f"models.loco.model.{UPSTREAM_ATTR}",
            "replaced_function": f"{replaced.__module__}.{replaced.__name__}",
            "mass_attribute": MASS_ATTR, "pair_attribute": RD.PAIR_ATTR,
            "mass": "logsumexp(label and partner logits) - logsumexp(all logits) at F2's position"}


def uninstall():
    import models.loco.model as upstream_model

    if getattr(upstream_model, UPSTREAM_ATTR) is mass_target_probs:
        setattr(upstream_model, UPSTREAM_ATTR, mass_target_probs.replaced)
