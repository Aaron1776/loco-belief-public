"""CPU tests for the Phase 4 driver flags and the fix registry (src/fixes, D27). No model.

The central check (condition on D27): with no fix flag both drivers are the Phase 3
drivers. The argument values Phase 3 had are unchanged, every new option is at its off value, the
"fixes" list is empty, and the run id and results path are Phase 3's.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fixes as FX  # noqa: E402
from src.diagnostics import released_eval as RE  # noqa: E402
from src.p3 import train_released as TR  # noqa: E402
from src.p4 import observe as OB  # noqa: E402

CFG = "configs/repro/train_llama2_7b_implication.json"
# Phase 5 driver options (D30), off by default
P5_OPTIONS = {"readout", "log_space_wmc", "label_mass_weight", "log_grad_norm"}  # P7 options (D39) at their off values too

# Argument values of the Phase 3 training driver at dev ee2b082 for
# `--config <cfg> --gen-pad-from-tokenizer --run-id <id>` minus the two given values
P3_TRAIN_DEFAULTS = {"torch_seed": 1337, "py_seed": 1337, "gen_pad_from_tokenizer": False, "no_detect_anomaly": False,
                     "checkpoints_dir": "checkpoints", "run_id": None, "out_dir": None}
# Argument values of the Phase 3 evaluation driver at dev ee2b082 with only --config and --out-dir given
P3_EVAL_DEFAULTS = {"formats": [0, 1, 2, 3], "splits": ["calibration", "silver"], "torch_seed": 1337, "py_seed": 1337,
                    "limit_batches": None, "gen_pad_from_tokenizer": False, "check": "V10", "checkpoint": None,
                    "checkpoint_load": "adapter", "peft_no_torchao": False, "phase": "2", "env_lock": "env/lock-spark.txt",
                    "container_tag": "loco-belief:dev", "variant": None}


def test_training_driver_without_flags_is_phase_3():
    args = TR.build_parser().parse_args(["--config", CFG])
    ns = vars(args)
    assert ns["config"] == CFG
    for k, v in P3_TRAIN_DEFAULTS.items():
        assert ns[k] == v, k
    new = set(ns) - set(P3_TRAIN_DEFAULTS) - {"config"}
    # Phase 5 options (src/p5/flags.py, D30) are listed here at their off values; tests/test_p5_flags.py
    # checks that with them off the driver is the Phase 4 driver
    assert new == {"phase", "observe_e1", "smoke_batches", "log_gen_tokens"} | {FX.dest(f) for f in FX.FIXES} | P5_OPTIONS
    assert all(ns[k] in (None, False) for k in P5_OPTIONS)
    assert ns["phase"] == "3" and ns["observe_e1"] is False and ns["smoke_batches"] is None and ns["log_gen_tokens"] is False
    assert all(ns[FX.dest(f)] is False for f in FX.FIXES)
    fixes = FX.fix_ids(args)
    assert fixes == []
    for variant in ("implication", "all", "negation"):
        rid = TR.default_run_id(args.phase, variant, args.torch_seed, fixes, args.smoke_batches)
        assert rid == f"3_{variant}_published_f01_1337"  # the Phase 3 run ids (verification 3.2-*)
        assert TR.default_out_dir(args.phase, rid) == f"results/p3/3_{variant}_published_f01_1337"


def test_evaluation_driver_without_flags_is_phase_3():
    args = RE.build_parser().parse_args(["--config", "configs/p3/eval_llama2_7b_all_4bit.json", "--out-dir", "results/x"])
    ns = vars(args)
    for k, v in P3_EVAL_DEFAULTS.items():
        assert ns[k] == v, k
    new = set(ns) - set(P3_EVAL_DEFAULTS) - {"config", "out_dir"}
    assert new == {"train_results", "log_gen_tokens"} | {FX.dest(f) for f in RE.EVAL_FIXES if f in FX.FIXES}
    assert ns["train_results"] is None and ns["log_gen_tokens"] is False
    assert FX.fix_ids(args) == []


def test_no_fix_installs_nothing():
    marker = SimpleNamespace()
    assert FX.install_model_fixes([], marker) == {}
    assert vars(marker) == {}


def test_run_id_suffix_and_smoke_prefix():
    assert FX.run_id_suffix([]) == ""
    assert FX.run_id_suffix(["F1"]) == "_F1"
    assert FX.run_id_suffix(["F1", "F2", "F3", "F4", "F6", "F7"]) == "_F123467"
    assert TR.default_run_id("4", "implication", 1337, ["F1"]) == "4_implication_published_f01_1337_F1"
    assert TR.default_run_id("4", "all", 1337, ["F1", "F2", "F3", "F4", "F6", "F7"]) == "4_all_published_f01_1337_F123467"
    assert TR.default_run_id("4", "all", 1337, ["F1"], smoke_batches=3) == "smoke_4_all_published_f01_1337_F1"
    assert TR.default_out_dir("4", "4_all_published_f01_1337_F1") == "results/p4/4_all_published_f01_1337_F1"


def test_registry_entries_are_well_formed():
    assert "F5" not in FX.ORDER  # antecedent-only grounding is not a fix (D19)
    for fid, entry in FX.FIXES.items():
        assert fid in FX.ORDER
        assert set(entry) >= {"module", "summary", "acts_on"}
        assert entry["module"] == f"src.fixes.{entry['module'].rsplit('.', 1)[1]}" and entry["module"].rsplit(".", 1)[1].startswith(fid.lower() + "_")
        assert FX.flag(fid) == f"--fix-{fid.lower()}"


def test_each_flag_adds_exactly_its_id():
    for fid in FX.FIXES:
        args = TR.build_parser().parse_args(["--config", CFG, FX.flag(fid)])
        assert FX.fix_ids(args) == [fid]


def test_fix_ids_follow_registry_order():
    flags = [FX.flag(f) for f in reversed(list(FX.FIXES))]
    args = TR.build_parser().parse_args(["--config", CFG] + flags)
    assert FX.fix_ids(args) == [f for f in FX.ORDER if f in FX.FIXES]


# ---- E1 batch observer (src/p4/observe.py)

@pytest.mark.parametrize("signs,grounding,want", [
    ((1, 1), (-1, 1), True),    # implication-s11-gx1, the case V4 found on real data
    ((1, 0), (-1, 0), True),    # s10-gx0
    ((0, 1), (-1, 1), True),    # s01-gx1
    ((0, 0), (-1, 0), True),    # s00-gx0
    ((1, 1), (-1, 0), False),   # consequent grounded, literal false: full model
    ((1, 1), (1, -1), False),   # antecedent only
    ((1, 1), (0, 1), False),    # both grounded
    ((1, 1), (-1, -1), False),
    ((1, 1), None, False),
])
def test_e1_pattern(signs, grounding, want):
    assert OB.is_e1_pattern(signs, grounding) is want


def test_e1_pattern_count_and_observer_pass_through():
    symbols = [[1, 1], [1, 0], [1, 1]]
    facts = [(-1, 1), (-1, 1), (0, -1)]
    assert OB.e1_pattern_count(symbols, facts, "implication") == 1
    assert OB.e1_pattern_count(symbols, None, "negation") == 0
    seen, calls = [], []

    class CM:
        def sl(self, p1, p2, batch_symbols, batch_facts, constraint, p1_not=None, p2_not=None):
            calls.append((p1, p2, batch_symbols, batch_facts, constraint, p1_not, p2_not))
            return "loss"

    cm = CM()
    OB.observe_sl(cm, seen.append)
    out = cm.sl(p1="a", p2="b", p1_not=None, p2_not=None, batch_symbols=symbols, batch_facts=facts, constraint="implication")
    assert out == "loss" and seen == [1]
    assert calls == [("a", "b", symbols, facts, "implication", None, None)]


# ---- Phase 4 evaluation configs

def test_p4_eval_configs_are_the_phase_3_path_b_config_with_the_new_checkpoints():
    import json

    base = json.loads((ROOT / "configs/p3/eval_llama2_7b_all_4bit.json").read_text())
    files = sorted((ROOT / "configs/p4").glob("eval_llama2_7b_*_4bit.json"))
    assert len(files) == 10  # three runs, the repeat of the all-fixes F-IMP run (D27 l) and the control run (D28), epochs 3 and 4
    seen = set()
    for f in files:
        cfg = json.loads(f.read_text())
        assert {k: v for k, v in cfg.items() if k != "checkpoint"} == {k: v for k, v in base.items() if k != "checkpoint"}
        run_id, leaf = cfg["checkpoint"].split("/")[1:]
        variant = run_id.split("_")[1]
        epoch = int(leaf.split("-")[1])
        tags = {"4_implication_published_f01_1337_F1": "F1", "4_implication_published_f01_1337_F123467": "F123467",
                "4_implication_published_f01_1337_F123467_r2": "F123467_r2", "4_all_published_f01_1337_F123467": "F123467",
                "4_implication_published_f01_1338": "ctrl1338"}  # D28: released code, torch seed 1338
        assert run_id in tags
        assert leaf == f"epoch-{epoch}-{variant}_Llama-2-7b-hf" and epoch in (3, 4)  # upstream save path, trainer.py L165
        assert f.name == f"eval_llama2_7b_{variant}_{tags[run_id]}_ep{epoch}_4bit.json"
        seen.add((run_id, epoch))
    assert len(seen) == 10


def test_smoke_cut_creates_the_loader_iterator_on_every_iter_call():
    calls = []

    class Loader:
        def __len__(self):
            return 5

        def __iter__(self):
            calls.append("iter")
            return iter(range(5))

    cut = TR.FirstBatches(Loader(), 3)
    assert len(cut) == 3 and calls == []           # nothing drawn at construction
    first = iter(cut)
    assert calls == ["iter"]                       # created at the iter() call, before any batch is taken
    assert list(iter(cut)) == [0, 1, 2] and calls == ["iter", "iter"]
    assert list(first) == [0, 1, 2]
    assert len(TR.FirstBatches(Loader(), 9)) == 5


def test_smoke_cut_consumes_the_generator_like_the_bare_loader_under_tqdm_auto():
    """The random stream after a pass through tqdm.auto is the same with and without the cut,
    and the cut yields the bare loader's first batches."""
    torch = pytest.importorskip("torch")
    tqdm_auto = pytest.importorskip("tqdm.auto")
    from torch.utils.data import DataLoader

    data = list(range(40))
    torch.manual_seed(11)
    bare = [b.tolist() for b in tqdm_auto.tqdm(DataLoader(data, batch_size=4, shuffle=True), disable=True)]
    torch.manual_seed(11)
    cut = [b.tolist() for b in tqdm_auto.tqdm(TR.FirstBatches(DataLoader(data, batch_size=4, shuffle=True), 3), disable=True)]
    assert cut == bare[:3]
    torch.manual_seed(11)
    plain = [b.tolist() for b in DataLoader(data, batch_size=4, shuffle=True)]
    assert plain[:3] != bare[:3]  # without tqdm.auto's extra iter() the permutation seed is another draw
