"""Smoke test for the loco-belief:pinned-hf image (D23 track a).

Checks, in order (each prints one [smoke] line; the JSON summary goes to --out):
  versions   installed versions of the pinned and substituted packages, Python, CUDA
  compile    every .py under src/ and scripts/ compiles under this Python (in memory, no .pyc)
  tokenizer  AutoTokenizer on the cached NousResearch snapshot 8efe6c9b (D16), offline
  cuda       (GPU) arch list, device name and capability, fp32 and bf16 4096x4096 matmul vs CPU
  bnb        (GPU) bitsandbytes 4-bit NF4 quantize and dequantize of one tensor
  tiny4bit   (GPU) a tiny random LlamaForCausalLM (built from a config, nothing downloaded) loaded
             in 4-bit with upstream's BitsAndBytesConfig (model.py L254 to 263), then peft
             prepare_model_for_kbit_training and get_peft_model with upstream's LoraConfig, one
             forward and one 4-token sampled generate
With --cpu-only the GPU checks are skipped.

Run in loco-pin:
  docker exec -u 1000:1000 -w /workspace loco-pin python scripts/pin_spark/smoke.py \
      --out results/pin_spark/smoke/smoke.json
"""
import argparse
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL_ID = "NousResearch/Llama-2-7b-hf"
MODEL_REVISION = "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
PACKAGES = ("torch", "transformers", "tokenizers", "peft", "accelerate", "bitsandbytes", "huggingface-hub",
            "safetensors", "sentencepiece", "numpy", "regex", "scikit-learn", "scipy", "datasets", "pysdd",
            "triton", "typing_extensions")


def check_versions():
    import importlib.metadata as md

    out = {"python": platform.python_version(), "machine": platform.machine()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    import torch

    out["torch.version.cuda"] = torch.version.cuda
    out["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    out["matmul.allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
    out["cudnn.allow_tf32"] = torch.backends.cudnn.allow_tf32
    out["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    return out


def check_compile():
    bad = []
    n = 0
    for root in ("src", "scripts"):
        for p in sorted((REPO / root).rglob("*.py")):
            n += 1
            try:
                compile(p.read_text(), str(p), "exec")
            except SyntaxError as e:
                bad.append(f"{p.relative_to(REPO)}:{e.lineno}: {e.msg}")
    return {"files": n, "syntax_errors": bad, "ok": not bad}


def check_tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok("Is it true that an albatross is a bird? Answer: ").input_ids
    return {"class": type(tok).__name__, "len": len(tok), "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
            "padding_side": tok.padding_side, "example_ids": ids, "ok": True}


def check_cuda():
    import torch

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    out = {"arch_list": torch.cuda.get_arch_list(), "device": torch.cuda.get_device_name(0),
           "capability": list(torch.cuda.get_device_capability(0))}
    g = torch.Generator().manual_seed(0)
    a = torch.randn(4096, 4096, generator=g)
    b = torch.randn(4096, 4096, generator=g)
    ref = a.double() @ b.double()
    for dt in (torch.float32, torch.bfloat16):
        t0 = time.time()
        c = (a.to(0, dt) @ b.to(0, dt)).double().cpu()
        torch.cuda.synchronize()
        rel = ((c - ref).norm() / ref.norm()).item()
        out[str(dt)] = {"rel_err_vs_cpu_fp64": rel, "s": round(time.time() - t0, 3)}
    # fp32 with TF32 off gives about 1e-6 relative error; TF32 gives about 1e-3
    out["fp32_looks_like_tf32"] = out["torch.float32"]["rel_err_vs_cpu_fp64"] > 1e-4
    out["ok"] = out["torch.bfloat16"]["rel_err_vs_cpu_fp64"] < 1e-2
    return out


def check_bnb():
    import torch
    import bitsandbytes.functional as F

    x = torch.randn(256, 256, device=0, dtype=torch.bfloat16)
    q, state = F.quantize_4bit(x, quant_type="nf4", compress_statistics=True)
    y = F.dequantize_4bit(q, state)
    rel = ((y.float() - x.float()).norm() / x.float().norm()).item()
    return {"rel_err": rel, "ok": rel < 0.2}


def check_tiny4bit():
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32000, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, max_position_embeddings=256)
    with tempfile.TemporaryDirectory() as d:
        LlamaForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
        model = AutoModelForCausalLM.from_pretrained(
            d,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4"),
            torch_dtype=torch.bfloat16,
        )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    import bitsandbytes as bnb

    names = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)} - {"lm_head"})
    model = get_peft_model(model, LoraConfig(r=128, lora_alpha=16, target_modules=names, lora_dropout=0.05,
                                             bias="none", task_type="CAUSAL_LM"))
    ids = torch.tensor([[1, 338, 372, 1565, 393]], device=0)
    out = model(input_ids=ids)
    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, top_k=50, top_p=1.0,
                         temperature=1.0, max_new_tokens=4, pad_token_id=0)
    return {"model_class": type(model).__name__, "linear4bit_targets": names, "logits_shape": list(out.logits.shape),
            "logits_finite": bool(torch.isfinite(out.logits).all()), "generated_shape": list(gen.shape),
            "is_loaded_in_4bit": bool(getattr(model.get_base_model(), "is_loaded_in_4bit", False)),
            "ok": bool(torch.isfinite(out.logits).all()) and gen.shape[1] == ids.shape[1] + 4}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu-only", action="store_true", help="skip the GPU checks")
    ap.add_argument("--out", required=True, help="summary JSON path, repo-relative")
    args = ap.parse_args()
    checks = [("versions", check_versions), ("compile", check_compile), ("tokenizer", check_tokenizer)]
    if not args.cpu_only:
        checks += [("cuda", check_cuda), ("bnb", check_bnb), ("tiny4bit", check_tiny4bit)]
    res = {"cpu_only": args.cpu_only, "argv": sys.argv}
    for name, fn in checks:
        t0 = time.time()
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        r["s"] = round(time.time() - t0, 2)
        res[name] = r
        print(f"[smoke] {name}: {json.dumps(r, default=str)}", flush=True)
    res["all_ok"] = all(res[n].get("ok", True) for n, _ in checks)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(f"[smoke] all_ok {res['all_ok']}; wrote {out}")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
