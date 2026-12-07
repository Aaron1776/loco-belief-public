"""CPU tests for scripts/p3/run_eval_entailmentbank_ckpt.py (in-memory edits, patch files) and the
checkpoint helpers of src/diagnostics/released_eval.py. No model, no torch."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
_spec = importlib.util.spec_from_file_location("eb_ckpt", REPO / "scripts/p3/run_eval_entailmentbank_ckpt.py")
EB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EB)
from src.diagnostics import released_eval as RE  # noqa: E402

UPSTREAM = EB.UPSTREAM.read_text()


def test_upstream_blocks_present_exactly_once():
    for block in (EB.CHECKPOINT_BLOCK, EB.LOADED_LINE, EB.PROMPT_RELEASED, EB.SCORE_RELEASED):
        assert UPSTREAM.count(block) == 1


def test_released_variant_edits():
    src = EB.patched_source("released", gen_pad=True)
    assert EB.CHECKPOINT_BLOCK not in src and src.count(EB.CHECKPOINT_REPLACEMENT) == 1
    assert src.count(EB.GEN_PAD_LINE) == 1 and src.count(EB.PROMPT_RELEASED) == 1 and src.count(EB.SCORE_RELEASED) == 1
    assert "yes" not in src.split("prompt = ")[1].split("\n")[0]
    compile(src, "eb", "exec")


def test_ours_variant_differs_only_in_the_two_label_lines():
    rel = EB.patched_source("released", gen_pad=True).splitlines()
    ours = EB.patched_source("ours", gen_pad=True).splitlines()
    assert len(rel) == len(ours)
    changed = [(a, b) for a, b in zip(rel, ours) if a != b]
    assert len(changed) == 2
    assert changed[0][0] == EB.PROMPT_RELEASED.rstrip("\n") and changed[0][1] == EB.PROMPT_OURS.rstrip("\n")
    assert changed[1][0] == EB.SCORE_RELEASED.rstrip("\n") and changed[1][1] == EB.SCORE_OURS.rstrip("\n")
    # the ours prompt is the released prompt with the two label words swapped and nothing else
    assert EB.PROMPT_OURS.replace('\\"yes\\"', '\\"true\\"').replace('\\"no\\"', '\\"false\\"') == EB.PROMPT_RELEASED
    assert EB.SCORE_OURS.replace('"yes"', '"true"') == EB.SCORE_RELEASED


def test_no_gen_pad_by_default():
    assert EB.GEN_PAD_LINE not in EB.patched_source("released", gen_pad=False)


def test_patch_files_match_the_in_memory_edits():
    assert (REPO / "patches/p3_eval_entailmentbank_ckpt.diff").read_text() == EB.unified_patch("released", True)
    assert (REPO / "patches/p3_eval_entailmentbank_ours_yesno.diff").read_text() == EB.unified_patch("ours", True)


def test_unknown_variant_rejected():
    with pytest.raises(SystemExit):
        EB.patched_source("greedy")


def test_labels():
    assert EB.LABELS == {"released": ["true", "false"], "ours": ["yes", "no"]}


# ---- released_eval checkpoint helpers

def own_cfg(**kw):
    d = dict(r=128, lora_alpha=16, lora_dropout=0.05, bias="none", task_type=SimpleNamespace(value="CAUSAL_LM"),
             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    d.update(kw)
    return SimpleNamespace(**d)


SAVED = {"r": 128, "lora_alpha": 16, "lora_dropout": 0.05, "bias": "none", "task_type": "CAUSAL_LM",
         "target_modules": ["down_proj", "up_proj", "gate_proj", "o_proj", "v_proj", "k_proj", "q_proj"]}


def test_lora_config_match_ignores_target_module_order():
    assert RE.lora_config_mismatches(SAVED, own_cfg()) == {}


def test_lora_config_mismatch_reported():
    bad = RE.lora_config_mismatches({**SAVED, "r": 64}, own_cfg())
    assert bad == {"r": [64, 128]}
    bad = RE.lora_config_mismatches({**SAVED, "target_modules": ["q_proj"]}, own_cfg())
    assert "target_modules" in bad and bad["target_modules"][0] == ["q_proj"]


def test_norm_key_maps_file_and_model_names_to_one_form():
    file_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    peft_param = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"  # Path B (PeftModel)
    hf_param = "model.layers.0.self_attn.q_proj.lora_A.default.weight"  # Path A (transformers load_adapter)
    assert RE._norm_key(file_key) == RE._norm_key(peft_param) == RE._norm_key(hf_param) == "model.layers.0.self_attn.q_proj.lora_A.weight"


def test_checkpoint_files_requires_both_adapter_files(tmp_path):
    with pytest.raises(SystemExit):
        RE.checkpoint_files(str(tmp_path))
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(SystemExit):
        RE.checkpoint_files(str(tmp_path))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    d, cfg, w = RE.checkpoint_files(str(tmp_path))
    assert d == tmp_path and cfg == {} and w.name == "adapter_model.safetensors"


def test_sha256_file(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert RE.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_apply_peft_no_torchao_patches_the_dispatcher_module(monkeypatch):
    import types

    def real():
        raise ImportError("Found an incompatible version of torchao")

    fake = types.ModuleType("peft.tuners.lora.torchao")
    fake.is_torchao_available = real
    monkeypatch.setitem(sys.modules, "peft", types.ModuleType("peft"))
    monkeypatch.setitem(sys.modules, "peft.tuners", types.ModuleType("peft.tuners"))
    monkeypatch.setitem(sys.modules, "peft.tuners.lora", types.ModuleType("peft.tuners.lora"))
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.torchao", fake)
    info = RE.apply_peft_no_torchao()
    assert info["applied"] and info["patched"] == "peft.tuners.lora.torchao.is_torchao_available"
    assert fake.is_torchao_available() is False

