"""Phase 5 readout flag (plan section 9; D29 c, D30): `published` or `renormalized`.

published     as in Phase 4 with F2: the first token of the label (tokenized standalone, the id the
              published readout gathers, V5), softmax over the full vocabulary at the last
              non-padding position; false is 1 minus p inside the semantic loss (upstream
              utils/constraints.py L123), with EPS in the log (L125). Nothing is installed: the
              bound function stays F2's masked_target_probs.
renormalized  the same tokenization of the prompts and the labels, the same forward pass with the
              attention mask, the same position (F2's last_token_index). The raw logits of two ids
              are gathered there: the label's id and the id of its partner label (true/false,
              yes/no, correct/incorrect, right/wrong, from upstream FORMATS), each the first token
              after BOS of the word tokenized standalone, exactly as the published readout gathers
              the label. log_softmax over those two logits gives (log P(label), log P(partner)),
              so P(label) + P(partner) = 1 by construction.

The function returns p = exp(log P(label)) with the (B, 1) shape every caller expects, and attaches
the two log-probabilities to that tensor as the attribute `loco_log_pair` = (log P(label),
log P(partner)), both (B, 1). In the training path the tensor goes unchanged from
QA.get_formula_beliefs (models/loco/model.py L413 to 452, which returns the gathered tensors as they
come) through trainer.epoch (models/loco/trainer.py L249 to 269) to ConstraintManager.sl(), so the
log-space model count (src/p5/log_wmc.py) can read the pair there. With --log-space-wmc off the pair
is unused and sl() works on p as it does for the published readout (1 minus p, EPS): the
single-factor check of D29 (c).

Installed by rebinding models.loco.model.gpt_get_target_probs, after F2 has been installed (the
renormalized readout requires F2; the driver refuses it without --fix-f2). uninstall() puts back
the function it replaced.
"""
import torch

from src.fixes import f2_masked_readout as F2

UPSTREAM_ATTR = "gpt_get_target_probs"
VALUES = ("published", "renormalized")
DEFAULT = "published"
PAIR_ATTR = "loco_log_pair"


def partner_map(formats=None):
    """{label word: partner word} in both directions, from upstream FORMATS (label, negative).
    Raises if a word would get two different partners."""
    if formats is None:
        from models.loco.prompts import FORMATS as formats  # noqa: N811
    out = {}
    for fmt in formats:
        a, b = fmt["label"], fmt["negative"]
        for x, y in ((a, b), (b, a)):
            if out.setdefault(x, y) != y:
                raise ValueError(f"label {x!r} has two partners: {out[x]!r} and {y!r}")
    return out


_PARTNERS = None


def partners():
    global _PARTNERS
    if _PARTNERS is None:
        _PARTNERS = partner_map()
    return _PARTNERS


def first_label_ids(tokenizer, words, device):
    """First token after BOS of each word tokenized standalone, as upstream gpt_get_target_probs
    (model.py L482 to 484, L490). (B,) long tensor."""
    return tokenizer(words, padding=True, return_tensors="pt").to(device).input_ids[:, 1]


def renormalized_target_probs(model, tokenizer, inputs, targets, gpu_id):
    """Drop-in for upstream gpt_get_target_probs (same signature, same (B, 1) result shape)."""
    enc = tokenizer(inputs, padding=True, return_tensors="pt").to(gpu_id)  # B, L
    pmap = partners()
    try:
        others = [pmap[t] for t in targets]
    except KeyError as e:
        raise ValueError(f"renormalized readout: no partner label for {e.args[0]!r}") from None
    label_ids = first_label_ids(tokenizer, list(targets), gpu_id)
    other_ids = first_label_ids(tokenizer, others, gpu_id)
    logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits  # B, L, D
    idx = F2.last_token_index(enc.attention_mask).to(logits.device)
    rows = torch.arange(logits.shape[0], device=logits.device)
    at = logits[rows, idx]  # B, D: logits at the last non-padding position
    pair = torch.stack((at.gather(1, label_ids.to(at.device).unsqueeze(-1)).squeeze(-1),
                        at.gather(1, other_ids.to(at.device).unsqueeze(-1)).squeeze(-1)), dim=-1)  # B, 2
    lp = pair.log_softmax(-1)
    lp_label, lp_other = lp[:, 0:1], lp[:, 1:2]
    p = lp_label.exp()
    setattr(p, PAIR_ATTR, (lp_label, lp_other))
    return p


def log_pair(p):
    """The (log P(label), log P(partner)) pair attached by the renormalized readout, or None."""
    return getattr(p, PAIR_ATTR, None)


def install(readout, tokenizer=None):
    """Install the readout. `published` installs nothing and returns its provenance; `renormalized`
    requires F2's function to be bound (src/fixes/f2_masked_readout.install) and rebinds
    models.loco.model.gpt_get_target_probs. With a tokenizer, the label id pairs per format are
    recorded."""
    if readout not in VALUES:
        raise ValueError(f"unknown readout {readout!r}")
    import models.loco.model as upstream_model
    from models.loco.prompts import FORMATS

    current = getattr(upstream_model, UPSTREAM_ATTR)
    info = {"readout": readout}
    if readout == "published":
        info["bound_function"] = f"{current.__module__}.{current.__name__}"
        info["installed"] = False
    else:
        if current is not F2.masked_target_probs and current is not renormalized_target_probs:
            raise RuntimeError("the renormalized readout is installed over F2's masked readout; install F2 first")
        if current is not renormalized_target_probs:
            renormalized_target_probs.replaced = current
            setattr(upstream_model, UPSTREAM_ATTR, renormalized_target_probs)
        replaced = renormalized_target_probs.replaced
        info.update({"installed": True, "patched": f"models.loco.model.{UPSTREAM_ATTR}",
                     "replaced_function": f"{replaced.__module__}.{replaced.__name__}",
                     "position": "last non-padding token from the attention mask (F2 last_token_index)",
                     "normalization": "log_softmax over the logits of the label and its partner label",
                     "pair_attribute": PAIR_ATTR, "partners": partners()})
    if tokenizer is not None:
        ids = {}
        for k, fmt in enumerate(FORMATS[:4]):
            got = first_label_ids(tokenizer, [fmt["label"], fmt["negative"]], "cpu").tolist()
            ids[str(k)] = {fmt["label"]: int(got[0]), fmt["negative"]: int(got[1])}
        info["label_ids_formats_0_to_3"] = ids
    return info


def uninstall():
    """Put back the function the renormalized readout replaced (used by tests)."""
    import models.loco.model as upstream_model

    if getattr(upstream_model, UPSTREAM_ATTR) is renormalized_target_probs:
        setattr(upstream_model, UPSTREAM_ATTR, renormalized_target_probs.replaced)
