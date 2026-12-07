"""P5b launcher tests (scripts/p5b/run_prob_set.sh with PRINT_ONLY=1; D36 a, e, f, h). Nothing is run.

The number and kind of the jobs per mode; the eleven tags with their configs and generation runs; the
base model without a checkpoint and, in the dry run, without a generation run; GPU hidden in the CPU
jobs and visible in the model jobs; the base generation run's flags; the layout check on
implication_ren_LS_1337 only.
"""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/p5b/run_prob_set.sh"
TAGS = ["implication_F123467_r2", "all_F123467", "implication_pub_1338", "all_pub_1338", "implication_ren_LS_1337",
        "implication_ren_LS_1338", "all_ren_LS_1337", "all_ren_LS_1338", "implication_ren_EPS_1337", "implication_ren_LS_1337_lr1p5e-4"]


def commands(mode, **env):
    out = subprocess.run(["bash", str(SCRIPT), mode], cwd=ROOT, env={**os.environ, "PRINT_ONLY": "1", **env},
                         capture_output=True, text=True, check=True).stdout
    cmds, cur = [], None
    for line in out.splitlines():
        if line == "--- command":
            cur = []
            cmds.append(cur)
        else:
            cur.append(line)
    return cmds


def arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def gpu_hidden(cmd):
    return "CUDA_VISIBLE_DEVICES=" in cmd


def test_bad_mode():
    r = subprocess.run(["bash", str(SCRIPT), "nope"], cwd=ROOT, env={**os.environ, "PRINT_ONLY": "1"}, capture_output=True, text=True)
    assert r.returncode == 2


def test_dryrun():
    cmds = commands("dryrun")
    assert [arg(c, "--tag") for c in cmds] == TAGS + ["base_4bit"]
    for c in cmds:
        assert gpu_hidden(c) and "--dry-run" in c and arg(c, "--out-dir") == f"results/p5b/checks/dryrun/{arg(c, '--tag')}"
    for c in cmds[:-1]:
        tag = arg(c, "--tag")
        assert arg(c, "--gen-run") in (f"results/p5/{tag}", f"results/p4/{tag}")
        assert arg(c, "--config").endswith(f"eval_llama2_7b_{tag}_ep4_4bit.json")
    assert "--gen-run" not in cmds[-1] and arg(cmds[-1], "--config") == "configs/p5b/eval_llama2_7b_base_4bit.json"


def test_gpucheck_and_first():
    (c,) = commands("gpucheck")
    assert not gpu_hidden(c) and "/workspace/scripts/p5b/gpu_check.py" in c
    (c,) = commands("first")
    assert not gpu_hidden(c) and arg(c, "--tag") == "base_4bit" and "--gen-run" not in c and "--dry-run" not in c
    assert arg(c, "--out-dir") == "results/p5b/base_4bit" and arg(c, "--formats") == "0"


def test_rest():
    cmds = commands("rest")
    assert len(cmds) == 15
    models = cmds[:10]
    assert [arg(c, "--tag") for c in models] == TAGS
    for c in models:
        assert not gpu_hidden(c) and arg(c, "--out-dir") == f"results/p5b/{arg(c, '--tag')}" and "--train-results" in c
    for k, c in zip((0, 1), cmds[10:12]):
        assert "/workspace/scripts/v10/run_released_eval.py" in c and not gpu_hidden(c)
        for flag in ("--log-gen-tokens", "--fix-f3", "--fix-f4", "--fix-f7"):
            assert flag in c
        assert arg(c, "--formats") == str(k) and arg(c, "--splits") == "calibration"
        assert arg(c, "--config") == "configs/p5b/eval_llama2_7b_base_4bit.json"
        assert arg(c, "--out-dir") == f"results/p5b/base_4bit_gen/4bit_f{k}_s1337"
    resc, attach, layout = cmds[12:]
    assert gpu_hidden(resc) and "/workspace/scripts/p4/rescore.py" in resc and arg(resc, "--out") == "results/p5b/rescored/base_4bit_gen"
    assert gpu_hidden(attach) and "--attach" in attach and arg(attach, "--gen-run") == "results/p5b/base_4bit_gen"
    assert not gpu_hidden(layout) and "--layout-check" in layout and arg(layout, "--tag") == "implication_ren_LS_1337"
    assert arg(layout, "--out-dir") == "results/p5b/checks/layout_implication_ren_LS_1337"


def test_rest_resumes_from_a_step():
    full = commands("rest")
    cmds = commands("rest", FROM="all_ren_LS_1337")
    assert cmds == full[6:]
    assert [arg(c, "--tag") for c in cmds[:4]] == TAGS[6:]
    assert commands("rest", FROM="base_4bit_gen_f1") == full[11:]
    assert commands("rest", FROM="layout_implication_ren_LS_1337") == full[14:]
    assert commands("rest", FROM="implication_F123467_r2") == full
    r = subprocess.run(["bash", str(SCRIPT), "rest"], cwd=ROOT, env={**os.environ, "PRINT_ONLY": "1", "FROM": "nope"},
                       capture_output=True, text=True)
    assert r.returncode == 2


@pytest.mark.parametrize("tag", TAGS)
def test_configs_and_generation_runs_exist(tag):
    cmds = {arg(c, "--tag"): c for c in commands("rest")[:10]}
    c = cmds[tag]
    assert (ROOT / arg(c, "--config")).exists()
    assert (ROOT / arg(c, "--gen-run") / "4bit_f0_s1337" / "scores.json").exists()
    assert (ROOT / arg(c, "--train-results")).exists()
