"""CPU tests for the pure helpers of scripts/p4/forward_readout_probe.py (no model)."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("forward_probe", ROOT / "scripts/p4/forward_readout_probe.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def test_advance_to_finds_the_recorded_generator_state():
    torch.manual_seed(1337)
    for _ in range(42):
        torch.empty((), dtype=torch.int64).random_()
    target = P.torch_sha(torch)
    torch.manual_seed(1337)
    assert P.advance_to(torch, target) == 42
    assert P.torch_sha(torch) == target
    assert P.advance_to(torch, target) == 0  # already there: no draw
    torch.manual_seed(1337)
    assert P.advance_to(torch, "0" * 64, bound=5) is None


def test_a_real_loader_pass_is_reached_by_seed_draws():
    """One pass over a shuffled DataLoader consumes generator draws of the unit advance_to uses."""
    from torch.utils.data import DataLoader

    data = list(range(10))
    torch.manual_seed(7)
    for _ in DataLoader(data, batch_size=4, shuffle=True):
        pass
    for _ in DataLoader(data, batch_size=4, shuffle=False):
        pass
    target = P.torch_sha(torch)
    torch.manual_seed(7)
    assert P.advance_to(torch, target, bound=20) in (1, 2, 3, 4)


def test_loss_counts():
    c = P.loss_counts([0.0, 0.05, 0.1, 0.5, 19.99, 20.0, 23.03, 23.02])
    assert c["n"] == 8 and c["at_least_20"] == 3 and c["at_least_23"] == 2 and c["at_most_0.1"] == 3 and c["between"] == 2
    assert c["max"] == 23.03


def test_aggregate_and_markdown():
    ids = {0: [1565, 2089, 3009, 4541]}
    rows = []
    for i in range(4):
        rows.append({"batch": 0, "row": i, "list": "antecedent" if i < 2 else "neg_antecedent", "format": 0, "n_pad": i % 2,
                     "released": {"p": [0.1 * (i + 1), 0.0, 0.5, 0.0], "argmax": 3009 if i % 2 else 29896, "argmax_p": 0.9},
                     "true_last": {"p": [0.8, 0.1, 0.0, 0.0], "argmax": 1565, "argmax_p": 0.8}})
    agg = P.aggregate(rows, ids)
    s = agg["0"]["facts"]["released"]["padded"]
    assert s["n"] == 1 and s["aff_gathered"] == {"id": 1565, "mean": 0.2, "median": 0.2}
    assert s["argmax_fraction"] == {"aff_gathered": 0.0, "neg_gathered": 0.0, "aff_markerless": 1.0, "neg_markerless": 0.0, "other": 0.0}
    assert agg["0"]["facts"]["released"]["unpadded"]["argmax_fraction"]["other"] == 1.0
    assert agg["0"]["negated"]["true_last"]["padded"]["argmax_fraction"]["aff_gathered"] == 1.0
    rec = {"n_batches": 1, "epoch": 4, "batch_formats": [0], "input_reconstruction": {"verified": True}, "format_ids": {"0": ids[0]},
           "adapters": {"base": {"aggregate": agg, "loss": {"implication": {"batch_sums": [3.5], "by_format": {"0": P.loss_counts([0.5, 3.0])},
                                                                         "cap_by_case": P.cap_by_case(["s11-g1x", "s11-g0x"], [0.5, 3.0])}}}}}
    md = "\n".join(P.markdown(rec))
    assert "| base | 0 | facts | released | padded | 1 |" in md and "| base | implication | 0 | 2 | 3.5000 |" in md
    assert "| base | implication | s11-g1x | 1 | 0 | 0 | 1 |" in md and "| base | implication | antecedent true in the knowledge base | 1 | 0 | | |" in md


def test_a_pass_through_the_trainers_tqdm_takes_one_more_seed_draw_than_the_bare_loader():
    import pytest

    tqdm_auto = pytest.importorskip("tqdm.auto")
    from torch.utils.data import DataLoader

    data = list(range(10))

    def draws_after(make_iterable):
        torch.manual_seed(7)
        for _ in make_iterable():
            pass
        target = P.torch_sha(torch)
        torch.manual_seed(7)
        return P.advance_to(torch, target, bound=20)

    bare = draws_after(lambda: DataLoader(data, batch_size=4, shuffle=True))
    wrapped = draws_after(lambda: tqdm_auto.tqdm(DataLoader(data, batch_size=4, shuffle=True), disable=True))
    assert bare == 2 and wrapped == 3


def test_case_names_and_cap_by_case():
    assert P.case_of((1, 1), (1, -1)) == "s11-g1x" and P.case_of((1, 0), (0, 0)) == "s10-g00" and P.case_of((1, 1), (-1, 1)) == "s11-gx1"
    c = P.cap_by_case(["s11-g1x", "s11-g1x", "s11-g0x", "s11-gx1"], [23.03, 0.01, 0.0, 23.02])
    assert c["by_case"]["s11-g1x"] == {"n": 2, "at_least_23": 1, "at_most_0.1": 1, "between": 0}
    assert c["antecedent_true"] == {"n": 2, "at_least_23": 1} and c["antecedent_not_true"] == {"n": 2, "at_least_23": 1}
