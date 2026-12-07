"""CPU tests for the Phase 3 reconstructed training configs (task 3.1) and the driver's bookkeeping."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CFG = ROOT / "configs" / "repro"
VARIANTS = ("implication", "all", "negation")
UPSTREAM_TRAIN_LLAMA = ROOT / "third_party" / "loco-llm" / "configs" / "train_llama.json"


def load(v):
    return json.loads((CFG / f"train_llama2_7b_{v}.json").read_text())


def test_configs_differ_only_in_constraint_type():
    cfgs = {v: load(v) for v in VARIANTS}
    for v, c in cfgs.items():
        assert c["constraint_type"] == v
        base = {k: val for k, val in c.items() if k != "constraint_type"}
        ref = {k: val for k, val in cfgs["implication"].items() if k != "constraint_type"}
        assert base == ref


def test_configs_match_upstream_train_llama_except_documented_keys():
    up = json.loads(UPSTREAM_TRAIN_LLAMA.read_text())
    c = load("implication")
    changed = {k for k in up if up[k] != c.get(k)}
    assert changed == {"model", "wandb"}
    assert set(c) - set(up) == {"constraint_type"}
    assert c["model"] == "NousResearch/Llama-2-7b-hf" and c["wandb"] is False


def test_every_key_has_provenance_and_batch_arithmetic():
    prov = json.loads((CFG / "train_llama2_7b_provenance.json").read_text())
    c = load("all")
    assert set(prov["keys"]) == set(c)
    for k, entry in prov["keys"].items():
        assert entry["source"] and entry["status"]
        if k != "constraint_type":
            assert entry["value"] == c[k]
    # trainer.py L71: loader batch = batch_size // accumulation_steps
    assert c["batch_size"] // c["accumulation_steps"] == 64
    assert "weight_decay" in prov["implied_settings_not_in_the_config"]


def test_random_choice_wrapper_counts_without_changing_the_stream():
    from src.p3 import train_released as T

    class R:  # minimal stand-in for Recorder
        in_epoch = True
        format_counts = {"0": 0, "1": 0}

    orig = random.choice
    random.seed(1337)
    expected = [orig([0, 1]) for _ in range(50)] + [orig([5, 6, 7])]
    random.seed(1337)
    try:
        # install only the random.choice wrapper (same code path as install_wrappers)
        def choice(seq):
            v = orig(seq)
            if R.in_epoch and list(seq) == [0, 1]:
                R.format_counts[str(v)] += 1
            return v

        random.choice = choice
        got = [random.choice([0, 1]) for _ in range(50)] + [random.choice([5, 6, 7])]
    finally:
        random.choice = orig
    assert got == expected
    assert R.format_counts["0"] + R.format_counts["1"] == 50
    assert R.format_counts["0"] == expected[:50].count(0)
    assert T.TRAIN_FORMAT == "f01"


def test_hash_dir_is_sorted_and_relative(tmp_path):
    from src.p3.train_released import hash_dir, sha256_file

    (tmp_path / "b.txt").write_text("b")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("a")
    h = hash_dir(tmp_path)
    assert list(h) == ["b.txt", "sub/a.txt"]
    assert h["b.txt"] == sha256_file(tmp_path / "b.txt")
