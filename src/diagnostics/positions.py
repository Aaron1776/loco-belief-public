"""Readout position helpers. Torch only, so they can be tested on CPU without a model.

Upstream reads the next-token distribution at position -1 of a right-padded batch with no
attention mask (plan C1, C9). These helpers read it at each sequence's true last token instead
(plan V6(b)).
"""
import torch


def last_real_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last real (unmasked) token in each row of a RIGHT-padded batch.

    Raises if any row is not right-padded (a 0 followed by a 1), because the formula
    mask.sum - 1 is only correct for right padding.
    """
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must be (batch, length)")
    mask = attention_mask.long()
    if (mask[:, 1:] > mask[:, :-1]).any():
        raise ValueError("attention_mask is not right-padded")
    lengths = mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("a row has no real tokens")
    return lengths - 1


def gather_last(logits: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Logits at each row's true last token. (B, L, V) -> (B, V)."""
    idx = last_real_index(attention_mask).to(logits.device)
    rows = torch.arange(logits.shape[0], device=logits.device)
    return logits[rows, idx]


def n_pad(attention_mask: torch.Tensor) -> torch.Tensor:
    """Number of padding positions per row."""
    return attention_mask.shape[1] - attention_mask.long().sum(dim=1)
