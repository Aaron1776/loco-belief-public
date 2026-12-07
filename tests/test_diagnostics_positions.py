"""CPU tests for src/diagnostics/positions.py (true-last-token readout, plan V6(b))."""
import pytest
import torch

from src.diagnostics.positions import gather_last, last_real_index, n_pad


def _batch():
    # Three rows of real lengths 5, 3, 1 in a right-padded batch of length 5.
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    # logits[b, t, v] = 100 * b + 10 * t + v, so the gathered row identifies (b, t).
    b = torch.arange(3).view(3, 1, 1)
    t = torch.arange(5).view(1, 5, 1)
    v = torch.arange(4).view(1, 1, 4)
    logits = (100 * b + 10 * t + v).float()
    return logits, mask


def test_last_real_index():
    _, mask = _batch()
    assert last_real_index(mask).tolist() == [4, 2, 0]


def test_gather_last_picks_true_last_token():
    logits, mask = _batch()
    out = gather_last(logits, mask)
    assert out.shape == (3, 4)
    assert out[:, 0].tolist() == [40.0, 120.0, 200.0]


def test_position_minus_one_differs_for_padded_rows():
    logits, mask = _batch()
    published = logits[:, -1]
    true_last = gather_last(logits, mask)
    assert torch.equal(published[0], true_last[0])
    assert not torch.equal(published[1], true_last[1])
    assert not torch.equal(published[2], true_last[2])


def test_n_pad():
    _, mask = _batch()
    assert n_pad(mask).tolist() == [0, 2, 4]


def test_rejects_left_padding():
    with pytest.raises(ValueError):
        last_real_index(torch.tensor([[0, 1, 1], [1, 1, 1]]))


def test_rejects_empty_row():
    with pytest.raises(ValueError):
        last_real_index(torch.tensor([[0, 0, 0]]))
