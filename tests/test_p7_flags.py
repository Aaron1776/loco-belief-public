"""P7 driver option --label-mass-weight (src/p5/flags.py; D38 b, D39 b). CPU, no model.

Weight 0 (given or absent) is the Phase 5 path: the same run id, record block and manager mixins as a
Phase 5 renormalized log-space run, and (with pysdd) the same manager class methods; weight 1 gives the
run ids of D39 d, the record field and the mixin order; the guards refuse it without the renormalized
readout and the log-space count, a negative weight, and --log-grad-norm outside a smoke run with a weight.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fixes as FX  # noqa: E402
from src.p3 import train_released as TR  # noqa: E402
from src.p5 import flags as P5  # noqa: E402

CFG = "configs/repro/train_llama2_7b_implication.json"
ALL = ["--fix-f1", "--fix-f2", "--fix-f3", "--fix-f4", "--fix-f6", "--fix-f7"]
LS = ["--readout", "renormalized", "--log-space-wmc"]


def parse(extra, phase="5"):
    return TR.build_parser().parse_args(["--config", CFG, "--phase", phase] + extra)


def run_id(args, variant="implication"):
    return TR.default_run_id(args.phase, variant, args.torch_seed, FX.fix_ids(args), args.smoke_batches,
                             readout=P5.readout_of(args), p5_suffix=P5.run_id_suffix(args))


def test_weight_zero_is_the_phase_5_path():
    a, b = parse(ALL + LS), parse(ALL + LS + ["--label-mass-weight", "0"])
    for x in (a, b):
        P5.check(x, FX.fix_ids(x))
    assert P5.mass_weight(a) == P5.mass_weight(b) == 0.0
    assert run_id(a) == run_id(b) == "5_implication_renormalized_f01_1337_F123467_LS"
    assert P5.record_block(a, {"lr": 0.0003}) == P5.record_block(b, {"lr": 0.0003})
    assert "label_mass_weight" not in P5.record_block(b, {"lr": 0.0003})
    assert [m.__name__ for m in P5.extra_mixins(a)] == [m.__name__ for m in P5.extra_mixins(b)] == ["LogSpaceWmcMixin"]


def test_weight_one_run_ids_record_and_mixins():
    a = parse(ALL + LS + ["--label-mass-weight", "1"], phase="7")
    P5.check(a, FX.fix_ids(a))
    assert run_id(a) == "7_implication_renormalized_f01_1337_F123467_LS_M1"
    assert run_id(a, "all") == "7_all_renormalized_f01_1337_F123467_LS_M1"
    assert TR.default_out_dir(a.phase, run_id(a)) == "results/p7/7_implication_renormalized_f01_1337_F123467_LS_M1"
    blk = P5.record_block(a, {"lr": 0.0003})
    assert blk["label_mass_weight"] == 1.0 and blk["model_count"] == "log_space" and blk["readout"] == "renormalized"
    mix = P5.extra_mixins(a)
    assert [m.__name__ for m in mix] == ["LabelMassWeighted", "LogSpaceWmcMixin"]
    assert mix[0].__module__ == "src.p7.mass_wmc" and "sl" not in mix[0].__dict__ and mix[0].__mro__[1].__name__ == "LabelMassMixin"
    assert mix[0].label_mass_weight == 1.0
    assert P5.run_id_suffix(parse(ALL + LS + ["--label-mass-weight", "0.5"])) == "_LS_M0.5"


@pytest.mark.parametrize("extra", [["--readout", "renormalized"], ["--readout", "published"], []])
def test_weight_needs_the_renormalized_log_space_path(extra):
    a = parse(ALL + extra + ["--label-mass-weight", "1"])
    with pytest.raises(SystemExit):
        P5.check(a, FX.fix_ids(a))


def test_negative_weight_and_grad_norm_guards():
    a = parse(ALL + LS + ["--label-mass-weight", "-1"])
    with pytest.raises(SystemExit):
        P5.check(a, FX.fix_ids(a))
    for extra in (["--log-grad-norm"], ["--log-grad-norm", "--label-mass-weight", "1"], ["--log-grad-norm", "--smoke-batches", "3"]):
        a = parse(ALL + LS + extra)
        with pytest.raises(SystemExit):
            P5.check(a, FX.fix_ids(a))
    a = parse(ALL + LS + ["--log-grad-norm", "--label-mass-weight", "1", "--smoke-batches", "3", "--run-id", "smoke_x"])
    P5.check(a, FX.fix_ids(a))


def test_weight_zero_manager_is_phase_5_bit_for_bit():
    pytest.importorskip("pysdd")
    from src.diagnostics import sdd_e1 as E
    from src.p5 import log_wmc as LW

    E.load_upstream()
    a = parse(ALL + LS + ["--label-mass-weight", "0"])
    fixes = FX.fix_ids(a)
    p5 = FX.build_constraint_manager(fixes, extra_mixins=(LW.LogSpaceWmcMixin,))
    here = FX.build_constraint_manager(fixes, extra_mixins=P5.extra_mixins(a))
    assert [c.__name__ for c in type(here).__mro__] == [c.__name__ for c in type(p5).__mro__]
    assert type(here).sl is type(p5).sl
