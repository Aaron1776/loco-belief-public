"""P7 launcher and per-epoch parts tests (scripts/p7/run_p7.sh with PRINT_ONLY=1, scripts/p7/train_parts.py;
D39 c, d, e). Nothing is run on a GPU.

The smoke runs are the two weight-1 paths with --smoke-batches 3 --log-grad-norm; the trainings carry
--label-mass-weight 1 and the P7 run ids; each evaluation chain is the eight BeliefBank jobs of the
calibration-only set, the P5b readings on that generation run and the Mondo set under the corrected
condition, all with the final adapter's config; post-processing names the tag; an unknown mode is refused.
train_parts: the per-epoch means, the per-slot mass and its geometric mean, the row check
loss = renormalized + weight x mass, and the refusal of rows without the parts.
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "scripts/p7/run_p7.sh"


def commands(mode):
    env = dict(os.environ, PRINT_ONLY="1")
    for k in ("PHASE", "READOUT", "LOG_SPACE", "LABEL_MASS", "CONFIG", "SEED", "RUN_SUFFIX", "SMOKE_PREFIX"):
        env.pop(k, None)
    out = subprocess.run(["bash", str(SCRIPT), mode], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    cmds, cur = [], None
    for line in out.splitlines():
        if line == "--- command":
            cur = []
            cmds.append(cur)
        elif cur is not None:
            cur.append(line)
    return cmds


def arg(c, flag):
    return c[c.index(flag) + 1]


def test_unknown_mode():
    r = subprocess.run(["bash", str(SCRIPT), "nope"], cwd=ROOT, env=dict(os.environ, PRINT_ONLY="1"), capture_output=True)
    assert r.returncode == 2


def test_smoke_and_training():
    sm = commands("smoke")
    assert [arg(c, "--run-id") for c in sm] == ["smoke_7_implication_renormalized_f01_1337_F123467_LS_M1",
                                                "smoke_7_all_renormalized_f01_1337_F123467_LS_M1"]
    for c in sm:
        assert arg(c, "--smoke-batches") == "3" and "--log-grad-norm" in c and arg(c, "--label-mass-weight") == "1"
    for mode, rid in (("train_imp", "7_implication_renormalized_f01_1337_F123467_LS_M1"), ("train_all", "7_all_renormalized_f01_1337_F123467_LS_M1")):
        (c,) = commands(mode)
        assert arg(c, "--run-id") == rid and arg(c, "--label-mass-weight") == "1" and "--log-space-wmc" in c
        assert arg(c, "--readout") == "renormalized" and "--smoke-batches" not in c and "--log-grad-norm" not in c


@pytest.mark.parametrize("mode,tag,rid", [("eval_imp", "implication_mass_1337", "7_implication_renormalized_f01_1337_F123467_LS_M1"),
                                          ("eval_all", "all_mass_1337", "7_all_renormalized_f01_1337_F123467_LS_M1")])
def test_evaluation_chain(mode, tag, rid):
    cmds = commands(mode)
    assert len(cmds) == 10
    prob, mondo = cmds[8], cmds[9]
    assert "/workspace/scripts/p5b/run_prob_eval.py" in prob and arg(prob, "--gen-run") == f"results/p7/{tag}"
    assert arg(prob, "--out-dir") == f"results/p7/eval/{tag}/prob" and arg(prob, "--train-results") == f"results/p7/{rid}/results.json"
    assert "/workspace/scripts/p6/run_onto_eval.py" in mondo and arg(mondo, "--condition") == "corrected"
    assert arg(mondo, "--out-dir") == f"results/p7/eval/{tag}/mondo" and "--generation-only" not in mondo
    for c in (prob, mondo):
        assert arg(c, "--config") == f"configs/p7/eval_llama2_7b_{tag}_ep4_4bit.json" and (ROOT / arg(c, "--config")).exists()
        assert "CUDA_VISIBLE_DEVICES=" not in c


def test_post():
    cmds = commands("post_imp")
    assert cmds[0] == ["scripts/p5/run_postprocess.sh", "implication_mass_1337"]
    assert "scripts/p7/train_parts.py" in cmds[1] and arg(cmds[1], "--runs") == "results/p7/7_implication_renormalized_f01_1337_F123467_LS_M1"
    assert "scripts/p7/mass_tables.py" in cmds[2] and "CUDA_VISIBLE_DEVICES=" in cmds[1]


def _tp():
    spec = importlib.util.spec_from_file_location("p7_tp", ROOT / "scripts/p7/train_parts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_parts(tmp_path, monkeypatch):
    tp = _tp()
    monkeypatch.setattr(tp, "REPO", tmp_path)
    d = tmp_path / "run"
    d.mkdir()
    (d / "results.json").write_text(json.dumps({"run_id": "r", "p5": {"label_mass_weight": 1.0}}))
    rows = [{"epoch": 0, "batch": 0, "loss": 10.0, "sl_renormalized": 4.0, "sl_mass": 6.0, "slots": 3},
            {"epoch": 0, "batch": 1, "loss": 5.0, "sl_renormalized": 2.0, "sl_mass": 3.0, "slots": 3,
             "grad_norm_renormalized": 1.0, "grad_norm_mass": 2.0, "grad_norm_total": 2.5},
            {"epoch": 1, "batch": 0, "loss": 1.0, "sl_renormalized": 1.0, "sl_mass": 0.0, "slots": 3}]
    (d / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    t = tp.run_table("run")
    e0 = t["epochs"][0]
    assert e0["rows"] == 2 and e0["mean_sl_mass"] == 4.5 and e0["per_slot_mass"] == 9.0 / 6
    assert e0["geometric_mean_pair_mass"] == math.exp(-1.5) and t["max_abs_loss_minus_parts"] == 0.0
    assert t["epochs"][1]["per_slot_mass"] == 0.0 and len(t["grad_norms"]) == 1
    assert "| 0 | 2 | True |" in "\n".join(tp.markdown([t]))
    (d / "train_log.jsonl").write_text(json.dumps({"epoch": 0, "batch": 0, "loss": 1.0}) + "\n")
    with pytest.raises(SystemExit):
        tp.run_table("run")


def test_compare():
    (c,) = commands("compare")
    assert "scripts/p7/compare.py" in c and arg(c, "--out") == "results/p7/summary_p7" and "--require-complete" in c
    assert "CUDA_VISIBLE_DEVICES=" in c


# D41: the SEED option (second seed of the two-label readout)

MODES = ("gpucheck", "smoke", "train_imp", "train_all", "eval_imp", "eval_all", "post_imp", "post_all", "compare")


def _all_modes(seed=None):
    import re

    out = []
    for m in MODES:
        env = dict(os.environ, PRINT_ONLY="1")
        for k in ("PHASE", "READOUT", "LOG_SPACE", "LABEL_MASS", "SMOKE_PREFIX", "RUN_SUFFIX", "SEED"):
            env.pop(k, None)
        if seed:
            env["SEED"] = seed
        txt = subprocess.run(["bash", str(SCRIPT), m], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
        out.append(f"=== run_p7.sh {m}\n" + re.sub(r"(LOCO_CODE_GIT_HASH=)[0-9a-f]{40}(-dirty)?", r"\1<HEAD>", txt))
    return "".join(out)


def test_default_seed_commands_are_the_seed_1337_chain_byte_for_byte():
    assert _all_modes() == (ROOT / "tests/expectations/p7_launcher_commands_1337.txt").read_text()
    assert _all_modes("1337") == _all_modes()


def test_seed_1338():
    env = dict(os.environ, PRINT_ONLY="1", SEED="1338")
    for k in ("PHASE", "READOUT", "LOG_SPACE", "LABEL_MASS", "SMOKE_PREFIX", "RUN_SUFFIX"):
        env.pop(k, None)
    run = lambda m: [c for c in _split(subprocess.run(["bash", str(SCRIPT), m], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout)]  # noqa: E731
    sm = run("smoke")
    assert [arg(c, "--run-id") for c in sm] == ["smoke_7_implication_renormalized_f01_1338_F123467_LS_M1", "smoke_7_all_renormalized_f01_1338_F123467_LS_M1"]
    for mode, rid in (("train_imp", "7_implication_renormalized_f01_1338_F123467_LS_M1"), ("train_all", "7_all_renormalized_f01_1338_F123467_LS_M1")):
        (c,) = run(mode)
        assert arg(c, "--run-id") == rid and arg(c, "--torch-seed") == "1338" and arg(c, "--label-mass-weight") == "1"
        assert "--python-seed" not in c  # Python seed 1337, the driver's default
    for mode, tag, rid in (("eval_imp", "implication_mass_1338", "7_implication_renormalized_f01_1338_F123467_LS_M1"),
                           ("eval_all", "all_mass_1338", "7_all_renormalized_f01_1338_F123467_LS_M1")):
        cmds = run(mode)
        assert len(cmds) == 10
        for c in cmds[8:]:
            cfg = arg(c, "--config")
            assert cfg == f"configs/p7/eval_llama2_7b_{tag}_ep4_4bit.json" and rid in (ROOT / cfg).read_text()
            assert arg(c, "--train-results") == f"results/p7/{rid}/results.json"
        assert arg(cmds[9], "--eval-seed") == "1337"
    assert run("post_imp")[0] == ["scripts/p5/run_postprocess.sh", "implication_mass_1338"]
    bad = subprocess.run(["bash", str(SCRIPT), "smoke"], cwd=ROOT, env=dict(env, SEED="1339"), capture_output=True)
    assert bad.returncode == 2


def _split(out):
    cmds, cur = [], None
    for line in out.splitlines():
        if line == "--- command":
            cur = []
            cmds.append(cur)
        elif cur is not None:
            cur.append(line)
    return cmds
