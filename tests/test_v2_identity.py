"""Tests for scripts/v2/compare_identity.py on tiny synthetic models.

Model A stores all tensors in one shard; model B splits the same tensors
across two shards and changes exactly one tensor. The comparison must match
tensors by name regardless of shard layout and flag only the changed one.
"""

import importlib.util
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v2" / "compare_identity.py"
spec = importlib.util.spec_from_file_location("compare_identity", SCRIPT)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def _tensors():
    g = torch.Generator().manual_seed(0)
    return {
        "embed.weight": torch.randn(8, 4, generator=g).to(torch.float16),
        "layer.0.w": torch.randn(4, 4, generator=g).to(torch.bfloat16),
        "layer.1.w": torch.randn(4, 4, generator=g).to(torch.bfloat16),
        "norm.weight": torch.ones(4, dtype=torch.float16),
    }


def _write_common(d: Path, tok_extra: str, cfg: dict):
    d.mkdir()
    (d / "tokenizer.model").write_bytes(b"spm")
    (d / "tokenizer.json").write_text(json.dumps({"model": {"vocab": [1, 2, 3]}}))
    (d / "tokenizer_config.json").write_text(json.dumps({"pad": None, "extra": tok_extra}))
    (d / "special_tokens_map.json").write_text(json.dumps({"bos": "<s>"}))
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 1}))


def _make_models(tmp_path: Path):
    t = _tensors()
    a, b = tmp_path / "a", tmp_path / "b"
    _write_common(a, "x", {"hidden": 4, "dtype": "float16"})
    _write_common(b, "y", {"hidden": 4, "dtype": "float16", "only_b": True})
    save_file(t, str(a / "model.safetensors"))
    changed = dict(t)
    changed["layer.1.w"] = t["layer.1.w"].clone()
    changed["layer.1.w"][0, 0] += 1
    save_file({k: changed[k] for k in ("embed.weight", "layer.0.w")},
              str(b / "model-00001-of-00002.safetensors"))
    save_file({k: changed[k] for k in ("layer.1.w", "norm.weight")},
              str(b / "model-00002-of-00002.safetensors"))
    return a, b


def test_tensor_matching_across_shard_layouts(tmp_path):
    a, b = _make_models(tmp_path)
    s = ci.run(a, b, "a", "b", tmp_path / "out")
    v2 = s["v2"]
    assert v2["tensors"] == {"compared": 4, "identical": 3, "differing": 1,
                             "only_in_a": 0, "only_in_b": 0}
    assert v2["differing_tensors"] == ["layer.1.w"]
    assert v2["a"]["weight_format"] == "safetensors"
    assert len(v2["a"]["shard_sha256"]) == 1 and len(v2["b"]["shard_sha256"]) == 2
    assert v2["shard_files_identical"] is False
    rows = (tmp_path / "out" / "tensor_hashes.csv").read_text().splitlines()
    assert len(rows) == 5  # header plus four tensors


def test_file_and_config_diffs(tmp_path):
    a, b = _make_models(tmp_path)
    ci.run(a, b, "a", "b", tmp_path / "out")
    files = json.loads((tmp_path / "out" / "files_and_config.json").read_text())
    tok = {r["file"]: r for r in files["tokenizer_files"]}
    assert tok["tokenizer.model"]["identical_bytes"] is True
    assert tok["tokenizer.json"]["identical_bytes"] is True
    assert tok["tokenizer_config.json"]["identical_bytes"] is False
    assert tok["tokenizer_config.json"]["json_diffs"] == [
        {"key": "extra", "kind": "value_differs", "a": "x", "b": "y"}]
    cfg = {r["file"]: r for r in files["config_files"]}
    assert cfg["config.json"]["json_diffs"] == [
        {"key": "only_b", "kind": "only_in_b", "b": True}]
    assert cfg["generation_config.json"]["identical_bytes"] is True


def test_identical_models(tmp_path):
    a, _ = _make_models(tmp_path)
    s = ci.run(a, a, "a", "a", tmp_path / "out")
    assert s["v2"]["tensors"]["differing"] == 0
    assert s["v2"]["shard_files_identical"] is True


def test_json_diff_lists_and_types():
    assert ci.json_diff([1, 2, 3], [1, 5, 3, 4]) == [
        {"key": "", "kind": "list_differs", "len_a": 3, "len_b": 4, "first_diff_index": 1}]
    assert ci.json_diff({"x": 1}, {"x": True}) == [
        {"key": "x", "kind": "value_differs", "a": 1, "b": True}]
