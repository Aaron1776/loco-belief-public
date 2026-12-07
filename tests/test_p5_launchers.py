"""Phase 5 launcher options (scripts/p4/run_train.sh, scripts/p4/run_eval_set.sh; D30). CPU, bash only.

(1) With no Phase 5 option the launchers issue exactly the Phase 4 commands. The expectation file
tests/expectations/p4_launcher_commands.txt was generated, never edited, by the committed command
  scripts/p5/launcher_expectations.sh 6fc794d tests/expectations/p4_launcher_commands.txt
which runs the two scripts of commit 6fc794d (the last commit before Phase 5) with a docker stub that
writes every argument on its own line. Here the current scripts run with PRINT_ONLY=1 and the same
git stub (a fixed hash), and the output must be byte-equal to the expectation, block by block.
(2) The Phase 5 settings issue the intended commands: the run id the training launcher passes equals
the driver's own default run id for the same flags, and the evaluation tags have the job list of D30.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fixes as FX  # noqa: E402
from src.p3 import train_released as TR  # noqa: E402
from src.p5 import flags as P5  # noqa: E402

EXPECT = ROOT / "tests" / "expectations" / "p4_launcher_commands.txt"
HASH = "0123456789abcdef0123456789abcdef01234567"
# the blocks of scripts/p5/launcher_expectations.sh, in its order: (header, environment, script, arguments)
P4_BLOCKS = [
    ("run_train.sh implication f1", {}, "run_train.sh", ["implication", "f1"]),
    ("run_train.sh implication all", {}, "run_train.sh", ["implication", "all"]),
    ("run_train.sh all all", {}, "run_train.sh", ["all", "all"]),
    ("run_train.sh implication none SEED=1338", {"SEED": "1338"}, "run_train.sh", ["implication", "none"]),
    ("run_train.sh implication all RUN_SUFFIX=_r2", {"RUN_SUFFIX": "_r2"}, "run_train.sh", ["implication", "all"]),
    ("run_train.sh implication all --smoke-batches 3", {}, "run_train.sh", ["implication", "all", "--smoke-batches", "3"]),
    ("run_eval_set.sh implication_F1", {}, "run_eval_set.sh", ["implication_F1"]),
    ("run_eval_set.sh implication_F1 f23", {}, "run_eval_set.sh", ["implication_F1", "f23"]),
    ("run_eval_set.sh implication_F123467_r2", {}, "run_eval_set.sh", ["implication_F123467_r2"]),
    ("run_eval_set.sh all_F123467", {}, "run_eval_set.sh", ["all_F123467"]),
    ("run_eval_set.sh implication_ctrl1338", {}, "run_eval_set.sh", ["implication_ctrl1338"]),
]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture(scope="module")
def git_stub(tmp_path_factory):
    d = tmp_path_factory.mktemp("bin")
    g = d / "git"
    g.write_text(f'#!/usr/bin/env bash\nif [ "${{1:-}}" = rev-parse ]; then echo {HASH}; fi\nexit 0\n')
    g.chmod(0o755)
    return d


def print_only(git_stub, script, args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    e["PRINT_ONLY"] = "1"
    e["PATH"] = f"{git_stub}{os.pathsep}{e['PATH']}"
    for k in ("PHASE", "READOUT", "LOG_SPACE", "LABEL_MASS", "CONFIG", "SEED", "RUN_SUFFIX", "SMOKE_PREFIX"):
        if k not in (env or {}):
            e.pop(k, None)
    r = subprocess.run(["bash", str(ROOT / "scripts" / "p4" / script)] + args, env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def blocks_of(text):
    out, cur = {}, None
    for line in text.splitlines(keepends=True):
        if line.startswith("=== "):
            cur = line[4:].rstrip("\n")
            out[cur] = ""
        else:
            out[cur] += line
    return out


def commands(text):
    """Split print-only output into argument lists."""
    cmds = []
    for line in text.splitlines():
        if line == "--- command":
            cmds.append([])
        else:
            cmds[-1].append(line)
    return cmds


def test_expectation_file_has_every_block():
    got = blocks_of(EXPECT.read_text())
    assert list(got) == [b[0] for b in P4_BLOCKS]
    assert sum(t.count("--- command\n") for t in got.values()) == 40


@pytest.mark.parametrize("header,env,script,args", P4_BLOCKS, ids=[b[0] for b in P4_BLOCKS])
def test_phase_4_settings_issue_the_6fc794d_commands(git_stub, header, env, script, args):
    want = blocks_of(EXPECT.read_text())[header]
    got = print_only(git_stub, script, args, env)
    # the docker stub of the generator also wrote the program name; PRINT_ONLY prints it as argv[0]
    assert got == want


def _driver_args(cmd):
    i = cmd.index("/workspace/scripts/p3/train_released.py")
    return cmd[i + 1:]


P5_TRAIN = [
    ({"PHASE": "5", "READOUT": "published", "SEED": "1338"}, "implication", "5_implication_published_f01_1338_F123467"),
    ({"PHASE": "5", "READOUT": "published", "SEED": "1338"}, "all", "5_all_published_f01_1338_F123467"),
    ({"PHASE": "5", "READOUT": "renormalized", "LOG_SPACE": "1"}, "implication", "5_implication_renormalized_f01_1337_F123467_LS"),
    ({"PHASE": "5", "READOUT": "renormalized", "LOG_SPACE": "1", "SEED": "1338"}, "implication", "5_implication_renormalized_f01_1338_F123467_LS"),
    ({"PHASE": "5", "READOUT": "renormalized", "LOG_SPACE": "1"}, "all", "5_all_renormalized_f01_1337_F123467_LS"),
    ({"PHASE": "5", "READOUT": "renormalized", "LOG_SPACE": "1", "SEED": "1338"}, "all", "5_all_renormalized_f01_1338_F123467_LS"),
    ({"PHASE": "5", "READOUT": "renormalized"}, "implication", "5_implication_renormalized_f01_1337_F123467_EPS"),
    ({"PHASE": "5", "READOUT": "renormalized", "LOG_SPACE": "1", "RUN_SUFFIX": "_lr1p5e-4",
      "CONFIG": "configs/p5/train_llama2_7b_implication_lr1p5e-4.json"}, "implication",
     "5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4"),
]


@pytest.mark.parametrize("env,variant,want", P5_TRAIN, ids=[w for _, _, w in P5_TRAIN])
def test_phase_5_training_commands(git_stub, env, variant, want):
    cmds = commands(print_only(git_stub, "run_train.sh", [variant, "all"], env))
    assert len(cmds) == 1
    dargs = _driver_args(cmds[0])
    args = TR.build_parser().parse_args(dargs)
    assert args.run_id == want
    assert args.phase == "5" and args.observe_e1 and args.log_gen_tokens
    assert FX.fix_ids(args) == ["F1", "F2", "F3", "F4", "F6", "F7"]
    P5.check(args, FX.fix_ids(args))
    # the launcher's id is the driver's default id for the same flags (plus RUN_SUFFIX)
    default = TR.default_run_id(args.phase, variant, args.torch_seed, FX.fix_ids(args), args.smoke_batches,
                                readout=P5.readout_of(args), p5_suffix=P5.run_id_suffix(args))
    assert default + env.get("RUN_SUFFIX", "") == want
    assert args.config == env.get("CONFIG", f"configs/repro/train_llama2_7b_{variant}.json")
    assert args.torch_seed == int(env.get("SEED", "1337")) and args.py_seed == 1337
    assert args.readout == env["READOUT"] and args.log_space_wmc == (env.get("LOG_SPACE") == "1")


P5_TAGS_CORE = ["implication_pub_1338", "all_pub_1338", "implication_ren_LS_1337", "implication_ren_LS_1338",
                "all_ren_LS_1337", "all_ren_LS_1338"]
P5_TAGS_CHECK = ["implication_ren_EPS_1337", "implication_ren_LS_1337_lr1p5e-4"]


@pytest.mark.parametrize("tag", P5_TAGS_CORE + P5_TAGS_CHECK)
def test_phase_5_evaluation_commands(git_stub, tag):
    cmds = commands(print_only(git_stub, "run_eval_set.sh", [tag]))
    bb = [c for c in cmds if "/workspace/scripts/v10/run_released_eval.py" in c]
    eb = [c for c in cmds if "/workspace/scripts/p3/run_eval_entailmentbank_ckpt.py" in c]
    outs = [c[c.index("--out-dir") + 1] for c in bb]
    if tag in P5_TAGS_CORE:
        assert outs == [f"results/p5/{tag}/4bit_f0_s1337", f"results/p5/{tag}/4bit_f1_s1337",
                        f"results/p5/{tag}/4bit_f2_s1337", f"results/p5/{tag}/4bit_f3_s1337",
                        f"results/p5/{tag}_ep3/4bit_f0_s1337", f"results/p5/{tag}_ep3/4bit_f1_s1337"]
        assert len(eb) == 2 and [c[c.index("--variant") + 1] for c in eb] == ["released", "ours"]
        for c in eb:
            assert c[-3:] == ["--fix-f7", "--check", "5.3-EB"] and "--fix-f3" in c and "--fix-f4" not in c
        assert "--splits" not in bb[0] and "--splits" not in bb[1]  # formats 0 and 1 on both splits
    else:
        assert outs == [f"results/p5/{tag}/4bit_f0_s1337", f"results/p5/{tag}/4bit_f1_s1337",
                        f"results/p5/{tag}_ep3/4bit_f0_s1337", f"results/p5/{tag}_ep3/4bit_f1_s1337"]
        assert eb == []
    for c in bb:
        assert all(f in c for f in ("--fix-f3", "--fix-f4", "--fix-f7", "--log-gen-tokens"))
        assert "--gen-pad-from-tokenizer" not in c
        assert c[c.index("--phase") + 1] == "5"
        cfg = c[c.index("--config") + 1]
        ep = "ep3" if "_ep3/" in c[c.index("--out-dir") + 1] else "ep4"
        assert cfg == f"configs/p5/eval_llama2_7b_{tag}_{ep}_4bit.json"
        tr = c[c.index("--train-results") + 1]
        assert tr.startswith("results/p5/5_") and tr.endswith("/results.json")
        assert "--torch-seed" not in c  # evaluation sampling seed 1337 (the driver default) for every run
        assert c[c.index("--check") + 1].startswith(f"5.3-{tag}")
    assert len(cmds) == (8 if tag in P5_TAGS_CORE else 4)


# ---- P7 (D38, D39): LABEL_MASS on the training launcher ---------------------------------------------

P7_TRAIN = [("implication", "7_implication_renormalized_f01_1337_F123467_LS_M1"), ("all", "7_all_renormalized_f01_1337_F123467_LS_M1")]
P7_ENV = {"PHASE": "7", "READOUT": "renormalized", "LOG_SPACE": "1", "LABEL_MASS": "1"}


@pytest.mark.parametrize("variant,want", P7_TRAIN, ids=[w for _, w in P7_TRAIN])
def test_phase_7_training_commands(git_stub, variant, want):
    cmds = commands(print_only(git_stub, "run_train.sh", [variant, "all"], P7_ENV))
    assert len(cmds) == 1
    args = TR.build_parser().parse_args(_driver_args(cmds[0]))
    assert args.run_id == want and args.phase == "7" and args.label_mass_weight == 1.0
    assert args.readout == "renormalized" and args.log_space_wmc and args.observe_e1 and args.log_gen_tokens
    P5.check(args, FX.fix_ids(args))
    assert TR.default_run_id(args.phase, variant, args.torch_seed, FX.fix_ids(args), args.smoke_batches,
                             readout=P5.readout_of(args), p5_suffix=P5.run_id_suffix(args)) == want


@pytest.mark.parametrize("variant,want", P7_TRAIN, ids=[w for _, w in P7_TRAIN])
def test_phase_7_smoke_commands(git_stub, variant, want):
    cmds = commands(print_only(git_stub, "run_train.sh", [variant, "all", "--smoke-batches", "3", "--log-grad-norm"], P7_ENV))
    args = TR.build_parser().parse_args(_driver_args(cmds[0]))
    assert args.run_id == "smoke_" + want and args.smoke_batches == 3 and args.log_grad_norm
    P5.check(args, FX.fix_ids(args))


def test_bad_label_mass_is_refused(git_stub):
    e = dict(os.environ, PRINT_ONLY="1", PATH=f"{git_stub}{os.pathsep}{os.environ['PATH']}", **P7_ENV)
    e["LABEL_MASS"] = "3"
    r = subprocess.run(["bash", str(ROOT / "scripts" / "p4" / "run_train.sh"), "implication", "all"], env=e, capture_output=True, text=True)
    assert r.returncode == 2


@pytest.mark.parametrize("tag", ["implication_mass_1337", "all_mass_1337"])
def test_phase_7_evaluation_commands(git_stub, tag):
    cmds = commands(print_only(git_stub, "run_eval_set.sh", [tag]))
    bb = [c for c in cmds if "/workspace/scripts/v10/run_released_eval.py" in c]
    eb = [c for c in cmds if "/workspace/scripts/p3/run_eval_entailmentbank_ckpt.py" in c]
    outs = [c[c.index("--out-dir") + 1] for c in bb]
    assert outs == [f"results/p7/{tag}/4bit_f0_s1337", f"results/p7/{tag}/4bit_f1_s1337",
                    f"results/p7/{tag}/4bit_f2_s1337", f"results/p7/{tag}/4bit_f3_s1337",
                    f"results/p7/{tag}_ep3/4bit_f0_s1337", f"results/p7/{tag}_ep3/4bit_f1_s1337"]
    for c in bb:  # calibration split only (no silver), the Phase 5 condition
        assert c[c.index("--splits") + 1] == "calibration"
        assert all(f in c for f in ("--fix-f3", "--fix-f4", "--fix-f7", "--log-gen-tokens"))
        assert c[c.index("--phase") + 1] == "7" and c[c.index("--check") + 1].startswith(f"7.3-{tag}")
        ep = "ep3" if "_ep3/" in c[c.index("--out-dir") + 1] else "ep4"
        cfg = c[c.index("--config") + 1]
        assert cfg == f"configs/p7/eval_llama2_7b_{tag}_{ep}_4bit.json" and (ROOT / cfg).exists()
        assert c[c.index("--train-results") + 1].startswith("results/p7/7_")
    assert len(eb) == 2 and [c[c.index("--variant") + 1] for c in eb] == ["released", "ours"]
    assert all(c[-1] == "7.3-EB" for c in eb)
    assert len(cmds) == 8
