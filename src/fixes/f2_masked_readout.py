"""F2: published readout at the true last token, with the attention mask (C9; verification V6).

Upstream gpt_get_target_probs (models/loco/model.py L478 to 491) tokenizes the batch with padding,
runs the model on input_ids alone and reads the next-token distribution at position -1. On the
quantized decoder path the tokenizer pads on the right (L266 to 267), so for every padded row
position -1 is a padding token: 97 percent of training rows at batch 64 (V6).

The replacement keeps the published readout exactly: the same tokenization of the prompts and of
the label, the same softmax over the full vocabulary, the same gathered token (the first token
after BOS of the label tokenized standalone, plan C1). It changes two things: the attention mask
goes to the forward pass, and the distribution is read at each row's last non-padding position,
taken from the mask (right padding, left padding or no padding).

Installed by rebinding the module attribute models.loco.model.gpt_get_target_probs in memory. QA's
readout methods (get_formula_beliefs, infer_fact_prob, get_facts_loss) look that name up in the
module's globals at call time, so they use the replacement; the upstream file is not touched.
"""
import torch

UPSTREAM_ATTR = "gpt_get_target_probs"


def last_token_index(attention_mask):
    """Index of the last non-padding token in each row of a (B, L) attention mask.

    Works for right padding, left padding and no padding. Raises ValueError for a row with no real
    token or with real tokens that are not contiguous."""
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must be (batch, length)")
    mask = attention_mask.long()
    length = mask.shape[1]
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("a row has no real tokens")
    pos = torch.arange(length, device=mask.device).unsqueeze(0).expand_as(mask)
    last = torch.where(mask == 1, pos, torch.full_like(pos, -1)).max(dim=1).values
    first = torch.where(mask == 1, pos, torch.full_like(pos, length)).min(dim=1).values
    if ((last - first + 1) != counts).any():
        raise ValueError("attention_mask has non-contiguous real tokens")
    return last


def masked_target_probs(model, tokenizer, inputs, targets, gpu_id):
    """Drop-in replacement for upstream gpt_get_target_probs (same signature, same (B, 1) result)."""
    enc = tokenizer(inputs, padding=True, return_tensors="pt").to(gpu_id)  # B, L
    target_ids = tokenizer(targets, padding=True, return_tensors="pt").to(gpu_id).input_ids  # B, L
    target_toks = target_ids[:, 1:]
    probs = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits.softmax(-1)  # B, L, D
    idx = last_token_index(enc.attention_mask).to(probs.device)
    rows = torch.arange(probs.shape[0], device=probs.device)
    return torch.gather(probs[rows, idx], 1, target_toks[:, 0].unsqueeze(-1))


def install(qa=None):
    """Rebind models.loco.model.gpt_get_target_probs to masked_target_probs. Idempotent."""
    import models.loco.model as upstream_model

    current = getattr(upstream_model, UPSTREAM_ATTR)
    if current is not masked_target_probs:
        masked_target_probs.replaced = current
        setattr(upstream_model, UPSTREAM_ATTR, masked_target_probs)
    replaced = masked_target_probs.replaced
    return {"patched": f"models.loco.model.{UPSTREAM_ATTR}",
            "replaced_function": f"{replaced.__module__}.{replaced.__name__}",
            "position": "last non-padding token from the attention mask", "attention_mask_passed": True}


def uninstall():
    """Put the upstream function back (used by tests)."""
    import models.loco.model as upstream_model

    if getattr(upstream_model, UPSTREAM_ATTR) is masked_target_probs:
        setattr(upstream_model, UPSTREAM_ATTR, masked_target_probs.replaced)
