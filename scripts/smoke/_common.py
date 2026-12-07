"""Shared helpers for the Phase 0.4 smoke tests.

Quantization and LoRA settings mirror upstream `third_party/loco-llm/models/loco/model.py`
(plan C22): 4-bit NF4, double quantization, bfloat16 compute; LoRA r=128, alpha=16,
dropout 0.05 on every Linear4bit module.
"""
import json
import sys
import time

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def download(model_id):
    """Download weights (safetensors preferred), tokenizer, and configs. Returns (path, commit)."""
    files = HfApi().list_repo_files(model_id)
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin"
    patterns = [weights, "*.json", "*.model", "*.txt"]
    t0 = time.time()
    path = snapshot_download(model_id, allow_patterns=patterns)
    commit = HfApi().model_info(model_id).sha
    print(f"[download] {model_id} commit={commit} weights={weights} ({time.time() - t0:.1f}s)")
    return path, commit


def load_4bit(path):
    """Load a causal LM in 4-bit NF4 with the upstream quantization settings."""
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, quantization_config=config, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    return model, tokenizer


def count_4bit_layers(model):
    import bitsandbytes as bnb

    return sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())


def peak_gib():
    return torch.cuda.max_memory_allocated() / 2**30


def finish(result, checks):
    """Print the result as JSON and exit non-zero if any check failed."""
    result["checks"] = checks
    result["pass"] = all(checks.values())
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["pass"] else 1)
