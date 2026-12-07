"""P5b readings: one forward pass per batch at F2's answer position, no generation (D31 b, D36 c).

readings() tokenizes the prompts as F2's masked_target_probs does, runs one forward pass with the
attention mask, and derives from that single output:
  published     F2's operations exactly: logits.softmax(-1) over (B, L, D), the rows at
                last_token_index, and the gathered probability of the affirmative label's id (the
                first token after BOS of the label tokenized alone, as F2 gathers it). Also the
                partner label's probability from the same softmax row.
  renormalized  renormalized_target_probs' operations exactly: the logits at the same index, the
                two gathered logits stacked as (label, partner), log_softmax, exp.
  argmax        the argmax over the vocabulary of the logits at the read position.
Because the forward output is the same tensor and the operations are the same, the published and
renormalized values equal those two functions' bit for bit on the same prompts and layout
(tests/test_p5b_prob.py on stubs; scripts/p5b/gpu_check.py on the first training batch).

Layouts:
  right         (D36 c, the readings) the tokenizer's padding side as found, which in the 4-bit QA
                path outside generate is right (upstream model.py L267); no position_ids, so the
                model numbers the positions 0 .. L-1 and a right-padded row's real tokens sit at
                0 .. n-1. This is the call the loss made in training.
  left_mask_positions  (D36 f, the layout cross-check only) the tokenizer's padding side set to
                left for the call and restored after it, and position_ids built from the mask as
                transformers' generate builds them (cumsum of the mask minus 1, padding positions
                filled with 1), so a left-padded row's real tokens also sit at 0 .. n-1.
Nothing here is installed or patched; upstream is not touched.
"""
import torch

from src.fixes import f2_masked_readout as F2
from src.p5 import readout as RD

LAYOUTS = ("right", "left_mask_positions")


def mask_position_ids(attention_mask):
    """position_ids as transformers' generate builds them from a 2D attention mask."""
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 1)


def readings(model, tokenizer, prompts, affirmative, negative, gpu_id, layout="right", keep_logits=False):
    """Readings for one batch. Returns a dict of tensors on CPU:
    pub_aff (B, 1)   published P(affirmative), as F2.masked_target_probs returns it
    pub_neg (B,)     P(negative label) from the same full-vocabulary softmax row
    ren_aff (B, 1)   renormalized P(affirmative), as RD.renormalized_target_probs returns it
    lp_pair          (log P(affirmative), log P(negative)), each (B, 1), as RD.log_pair
    logit_aff, logit_neg (B,)   the two gathered logits
    argmax (B,)      argmax id at the read position
    finite           bool, every logit at the read position is finite
    index (B,)       the read position; ids (aff_id, neg_id)
    at (B, D)        the logits at the read position, only with keep_logits=True
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    side = tokenizer.padding_side
    try:
        if layout == "left_mask_positions":
            tokenizer.padding_side = "left"
        enc = tokenizer(prompts, padding=True, return_tensors="pt").to(gpu_id)  # B, L
        targets = [affirmative] * len(prompts)
        target_ids = tokenizer(targets, padding=True, return_tensors="pt").to(gpu_id).input_ids  # as F2
        aff_ids = RD.first_label_ids(tokenizer, targets, gpu_id)  # as RD (label)
        neg_ids = RD.first_label_ids(tokenizer, [negative] * len(prompts), gpu_id)  # as RD (partner)
    finally:
        tokenizer.padding_side = side
    kwargs = {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}
    if layout == "left_mask_positions":
        kwargs["position_ids"] = mask_position_ids(enc.attention_mask)
    logits = model(**kwargs).logits  # B, L, D
    # published: F2.masked_target_probs, same operations
    target_toks = target_ids[:, 1:]
    probs = logits.softmax(-1)  # B, L, D
    idx = F2.last_token_index(enc.attention_mask).to(probs.device)
    rows = torch.arange(probs.shape[0], device=probs.device)
    p_rows = probs[rows, idx]
    pub_aff = torch.gather(p_rows, 1, target_toks[:, 0].unsqueeze(-1))
    pub_neg = p_rows.gather(1, neg_ids.to(p_rows.device).unsqueeze(-1)).squeeze(-1)
    # renormalized: RD.renormalized_target_probs, same operations
    at = logits[rows, idx]  # B, D
    pair = torch.stack((at.gather(1, aff_ids.to(at.device).unsqueeze(-1)).squeeze(-1),
                        at.gather(1, neg_ids.to(at.device).unsqueeze(-1)).squeeze(-1)), dim=-1)  # B, 2
    lp = pair.log_softmax(-1)
    lp_label, lp_other = lp[:, 0:1], lp[:, 1:2]
    ren_aff = lp_label.exp()
    out = {
        "pub_aff": pub_aff.detach().cpu(), "pub_neg": pub_neg.detach().cpu(), "ren_aff": ren_aff.detach().cpu(),
        "lp_pair": (lp_label.detach().cpu(), lp_other.detach().cpu()),
        "logit_aff": pair[:, 0].detach().cpu(), "logit_neg": pair[:, 1].detach().cpu(),
        "argmax": at.argmax(-1).detach().cpu(), "finite": bool(torch.isfinite(at).all().item()),
        "index": idx.detach().cpu(), "ids": (int(target_toks[0, 0]), int(neg_ids[0])),
    }
    if int(target_toks[0, 0]) != int(aff_ids[0]):
        raise ValueError(f"F2's gathered id {int(target_toks[0, 0])} differs from the renormalized readout's {int(aff_ids[0])}")
    if keep_logits:
        out["at"] = at.detach().cpu()
    return out


def belief_class(p):
    """Belief P(true) > 0.5, strict (D36 d): 0.5 is false."""
    return "affirmative" if p > 0.5 else "negative"


def class_parser(value, affirmative, negative):
    """Parser for src/diagnostics/rescore.beliefs_from_rows: the per-row value is already the class."""
    if value not in ("affirmative", "negative", "invalid"):
        raise ValueError(f"not an answer class: {value!r}")
    return value


class_parser.needs_ids = True


def rows_from_readings(r, prompts):
    """Per-row floats and ids from one readings() result (Python floats are the float32 values)."""
    pub_aff = r["pub_aff"][:, 0].tolist()
    pub_neg = r["pub_neg"].tolist()
    ren_aff = r["ren_aff"][:, 0].tolist()
    ren_neg = r["lp_pair"][1][:, 0].exp().tolist()
    la, ln = r["logit_aff"].tolist(), r["logit_neg"].tolist()
    am = r["argmax"].tolist()
    out = []
    for i in range(len(prompts)):
        mass = pub_aff[i] + pub_neg[i]
        out.append({"logit_aff": la[i], "logit_neg": ln[i], "pub_aff": pub_aff[i], "pub_neg": pub_neg[i], "pair_mass": mass,
                    "share_aff": pub_aff[i] / mass if mass > 0 else float("nan"),
                    "share_neg": pub_neg[i] / mass if mass > 0 else float("nan"),
                    "ren_aff": ren_aff[i], "ren_neg": ren_neg[i], "argmax_id": am[i]})
    return out
