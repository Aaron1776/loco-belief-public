"""Phase 5 driver options (src/p5/flags.py; D29 c, D30). CPU, no model.

The central check, modelled on the no-option test of tests/test_p4_flags.py: with no Phase 5 option
the training driver is the Phase 4 driver for every Phase 4 fix set that was run (F1 alone, all six
fixes, none): the parsed values, the run id, the results path and the record fields are Phase 4's.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fixes as FX  # noqa: E402
from src.p3 import train_released as TR  # noqa: E402
from src.p5 import flags as P5  # noqa: E402

CFG = "configs/repro/train_llama2_7b_implication.json"
ALL = ["--fix-f1", "--fix-f2", "--fix-f3", "--fix-f4", "--fix-f6", "--fix-f7"]
# the Phase 4 runs (verification 4.2-*): driver flags (launcher fix sets f1, all, none) and run ids
P4_RUNS = [
    (["--fix-f1", "--gen-pad-from-tokenizer"], "1337", "4_implication_published_f01_1337_F1"),
    (ALL, "1337", "4_implication_published_f01_1337_F123467"),
    (ALL, "1337", "4_all_published_f01_1337_F123467"),
    (["--gen-pad-from-tokenizer", "--torch-seed", "1338"], "1338", "4_implication_published_f01_1338"),
]


def parse(extra):
    return TR.build_parser().parse_args(["--config", CFG, "--phase", "4"] + extra)


def run_id(args, variant="implication"):
    return TR.default_run_id(args.phase, variant, args.torch_seed, FX.fix_ids(args), args.smoke_batches,
                             readout=P5.readout_of(args), p5_suffix=P5.run_id_suffix(args))


@pytest.mark.parametrize("flags,seed,want", P4_RUNS, ids=[r[2] for r in P4_RUNS])
def test_without_phase5_options_the_driver_is_phase_4(flags, seed, want):
    args = parse(flags)
    assert P5.explicit(args) is False
    assert P5.readout_of(args) == "published"
    P5.check(args, FX.fix_ids(args))  # no refusal
    variant = "all" if want.startswith("4_all") else "implication"
    assert run_id(args, variant) == want
    assert TR.default_out_dir(args.phase, want) == f"results/p4/{want}"
    # the old signature, as Phase 4 called it, gives the same id
    assert TR.default_run_id(args.phase, variant, args.torch_seed, FX.fix_ids(args), args.smoke_batches) == want


def test_phase_5_run_ids():
    def rid(extra, variant="implication"):
        a = TR.build_parser().parse_args(["--config", CFG, "--phase", "5"] + ALL + extra)
        return run_id(a, variant)

    assert rid(["--readout", "published", "--torch-seed", "1338"]) == "5_implication_published_f01_1338_F123467"
    assert rid(["--readout", "published", "--torch-seed", "1338"], "all") == "5_all_published_f01_1338_F123467"
    assert rid(["--readout", "renormalized"]) == "5_implication_renormalized_f01_1337_F123467_EPS"


def test_renormalized_requires_f2():
    args = parse(["--fix-f1", "--readout", "renormalized"])
    with pytest.raises(SystemExit):
        P5.check(args, FX.fix_ids(args))
    args = parse(ALL + ["--readout", "renormalized"])
    P5.check(args, FX.fix_ids(args))


def test_record_block_when_given():
    args = parse(ALL + ["--readout", "published", "--torch-seed", "1338"])
    assert P5.explicit(args) is True
    blk = P5.record_block(args, {"lr": 0.0003})
    assert blk["readout"] == "published" and blk["lr"] == 0.0003
    assert blk["seed"] == {"torch": 1338, "python": 1337}


def test_phase_5_run_ids_with_the_log_space_flag():
    a = TR.build_parser().parse_args(["--config", CFG, "--phase", "5"] + ALL + ["--readout", "renormalized", "--log-space-wmc"])
    assert run_id(a) == "5_implication_renormalized_f01_1337_F123467_LS"
    a = TR.build_parser().parse_args(["--config", CFG, "--phase", "5", "--torch-seed", "1338"] + ALL
                                     + ["--readout", "renormalized", "--log-space-wmc"])
    assert run_id(a, "all") == "5_all_renormalized_f01_1338_F123467_LS"
    assert TR.default_out_dir(a.phase, run_id(a, "all")) == "results/p5/5_all_renormalized_f01_1338_F123467_LS"


@pytest.mark.parametrize("extra", [
    ["--log-space-wmc"],                                      # published readout
    ["--readout", "published", "--log-space-wmc"],            # published readout, explicit
])
def test_log_space_is_refused_with_the_published_readout(extra):
    args = parse(ALL + extra)
    with pytest.raises(SystemExit):
        P5.check(args, FX.fix_ids(args))


def test_log_space_requires_f1():
    args = parse(["--fix-f2", "--readout", "renormalized", "--log-space-wmc"])
    with pytest.raises(SystemExit):
        P5.check(args, FX.fix_ids(args))


def test_record_block_with_log_space():
    args = parse(ALL + ["--readout", "renormalized", "--log-space-wmc"])
    blk = P5.record_block(args, {"lr": 0.00015})
    assert blk == {"readout": "renormalized", "log_space_wmc": True, "model_count": "log_space", "lr": 0.00015,
                   "seed": {"torch": 1337, "python": 1337}}
    args = parse(ALL + ["--readout", "renormalized"])
    assert P5.record_block(args, {"lr": 0.0003})["model_count"] == "eps"
    assert P5.extra_mixins(args) == ()
    assert [m.__name__ for m in P5.extra_mixins(parse(ALL + ["--readout", "renormalized", "--log-space-wmc"]))] == ["LogSpaceWmcMixin"]


# ---- bit for bit: with both flags off the loss path is the Phase 4 path (pysdd, container) ---------------

PHASE4_FIX_SETS = {"F1": ["--fix-f1", "--gen-pad-from-tokenizer"], "F123467": ALL, "none": ["--gen-pad-from-tokenizer"]}


@pytest.mark.parametrize("name", list(PHASE4_FIX_SETS))
@pytest.mark.parametrize("p5_flags", [[], ["--readout", "published"]], ids=["no option", "readout published"])
def test_loss_path_with_flags_off_is_phase_4_bit_for_bit(name, p5_flags):
    pytest.importorskip("pysdd")
    torch = pytest.importorskip("torch")
    from src.diagnostics import sdd_e1 as E

    E.load_upstream()
    args = parse(PHASE4_FIX_SETS[name] + p5_flags)
    fixes = FX.fix_ids(args)
    p4 = FX.build_constraint_manager(fixes)                                     # Phase 4 driver
    p5 = FX.build_constraint_manager(fixes, extra_mixins=P5.extra_mixins(args))  # this driver
    assert [c.__name__ for c in type(p5).__mro__] == [c.__name__ for c in type(p4).__mro__]
    assert type(p5).sl is type(p4).sl and type(p5).grounded_constraint is type(p4).grounded_constraint
    n_vars = {"implication": 2, "inverse_implication": 2, "negation": 4, "all": 4}
    for ctype in ("implication", "inverse_implication", "negation", "all"):
        n = n_vars[ctype]
        for signs in E.SIGNS:
            for grounding in E.GROUNDINGS:
                for p in E.probe_vectors(n):
                    out = []
                    for cm in (p4, p5):
                        leaves = [torch.tensor([[float(x)]], dtype=torch.float64, requires_grad=True) for x in p]
                        kw = {"p1": leaves[0], "p2": leaves[1]}
                        if n == 4:
                            kw.update(p1_not=leaves[2], p2_not=leaves[3])
                        try:
                            loss = cm.sl(batch_symbols=[list(signs)], batch_facts=None if grounding is None else [tuple(grounding)],
                                         constraint=ctype, **kw)
                        except ValueError as e:
                            out.append(("ValueError", str(e)))
                            continue
                        loss.backward()
                        out.append((loss.detach(), [lf.grad for lf in leaves]))
                    a, b = out
                    if isinstance(a[0], str) or isinstance(b[0], str):
                        assert a == b
                        continue
                    assert torch.equal(a[0], b[0])
                    assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a[1], b[1]))
    # a trainer-shaped float32 batch (trainer.py L249 to 269): every grounded implication case that
    # the formula upstream compiles can satisfy (reference R1), as tests/test_p4_wmc.py builds it
    from src import wmc as W

    cases = [(sg, g) for sg in E.SIGNS for g in E.GROUNDINGS
             if g is not None and W.models(E.REFERENCES["R1"]("implication", sg, g), 2)]
    gen = torch.Generator().manual_seed(1337)
    raw = (0.05 + 0.9 * torch.rand(len(cases), 2, generator=gen))
    symbols = torch.tensor([list(sg) for sg, _ in cases])
    facts = [tuple(g) for _, g in cases]
    res = []
    for cm in (p4, p5):
        x = raw.clone().requires_grad_(True)
        loss = cm.sl(p1=x[:, 0:1], p2=x[:, 1:2], batch_symbols=symbols, batch_facts=facts, constraint="implication")
        loss.backward()
        res.append((loss.detach(), x.grad))
    assert torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])
