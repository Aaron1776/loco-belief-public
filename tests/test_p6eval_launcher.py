"""Phase 6.6 launcher tests (scripts/p6/run_onto_set.sh with PRINT_ONLY=1; D37 a, c, d, j). Nothing is run.

Twenty-one dry runs with the GPU hidden; base_4bit alone in first; the twenty jobs of rest in order (fifteen
corrected with readings, three released Phase 3 jobs and two seed-1338 repeats, generation only); FROM
resumes at a job and refuses an unknown name; every config and training record named exists.
"""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/p6/run_onto_set.sh"
CORRECTED = ["base_4bit", "p3_implication", "p3_all", "p3_negation", "p4_implication_F1", "p4_implication_F123467_r2", "p4_all_F123467",
             "p4_implication_ctrl1338", "implication_pub_1338", "all_pub_1338", "implication_ren_LS_1337", "implication_ren_LS_1338",
             "all_ren_LS_1337", "all_ren_LS_1338", "implication_ren_EPS_1337", "implication_ren_LS_1337_lr1p5e-4"]
RELEASED = ["p3_implication_released", "p3_all_released", "p3_negation_released"]
REPEATS = ["base_4bit_s1338", "p4_all_F123467_s1338"]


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


def test_bad_mode_and_unknown_from():
    env = {**os.environ, "PRINT_ONLY": "1"}
    assert subprocess.run(["bash", str(SCRIPT), "nope"], cwd=ROOT, env=env, capture_output=True).returncode == 2
    assert subprocess.run(["bash", str(SCRIPT), "rest"], cwd=ROOT, env={**env, "FROM": "nope"}, capture_output=True).returncode == 2


def test_dryrun():
    cmds = commands("dryrun")
    assert [arg(c, "--tag") for c in cmds] == CORRECTED + RELEASED + REPEATS
    for c in cmds:
        assert "CUDA_VISIBLE_DEVICES=" in c and "--dry-run" in c
        assert arg(c, "--out-dir") == f"results/p6/eval/checks/dryrun/{arg(c, '--tag')}"


def test_first_and_rest():
    (c,) = commands("first")
    assert arg(c, "--tag") == "base_4bit" and arg(c, "--condition") == "corrected" and "--generation-only" not in c
    assert "CUDA_VISIBLE_DEVICES=" not in c and "--train-results" not in c
    cmds = commands("rest")
    assert [arg(c, "--tag") for c in cmds] == CORRECTED[1:] + RELEASED + REPEATS
    for c in cmds:
        tag = arg(c, "--tag")
        assert "CUDA_VISIBLE_DEVICES=" not in c and arg(c, "--out-dir") == f"results/p6/eval/{tag}"
        assert arg(c, "--formats") == "0"
        if tag in RELEASED:
            assert arg(c, "--condition") == "released" and "--generation-only" in c and arg(c, "--eval-seed") == "1337"
        elif tag in REPEATS:
            assert arg(c, "--condition") == "corrected" and "--generation-only" in c and arg(c, "--eval-seed") == "1338"
        else:
            assert arg(c, "--condition") == "corrected" and "--generation-only" not in c and arg(c, "--eval-seed") == "1337"
    assert commands("rest", FROM="p3_all_released") == cmds[16:]
    assert commands("rest", FROM="p3_implication") == cmds


@pytest.mark.parametrize("i", range(21))
def test_files_exist(i):
    c = commands("dryrun")[i]
    assert (ROOT / arg(c, "--config")).exists()
    if "--train-results" in c:
        assert (ROOT / arg(c, "--train-results")).exists()
