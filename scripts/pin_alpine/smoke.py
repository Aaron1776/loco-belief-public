"""Smoke test of the pinned Alpine environment (D23 track b, env/environment-alpine.yml).

Checks, each recorded in the output JSON as pass or fail with its numbers:
  versions   every C21 pin (and the other pins the evaluation path imports) equals the installed version
  cuda       torch.version.cuda, cuDNN version, torch.cuda.get_arch_list() (sm_80 expected), device
             name, capability, driver version from nvidia-smi
  matmul     4096 x 4096 fp32 and bf16 matmul on the GPU against a float64 CPU reference
  bnb        a bitsandbytes 4-bit NF4 Linear (bf16 compute, double quantization, as upstream C22)
             forward on the GPU, against the same layer dequantized
  provenance numpy's runtime BLAS is mkl 2020.4; torch reports CUDA 11.8 and cuDNN 8700; the cuBLAS mapped
             into the process is the env's nvidia-channel libcublas 11.11.3.6 (D24)
  pysdd      compile a -> b over two variables with pysdd, enumerate its models
  upstream   import upstream utils.constraints, models.loco.model, models.loco.trainer (needs the
             submodule on PYTHONPATH: run through scripts/upstream_env.sh)

Usage (on a GPU node, env activated):
  scripts/upstream_env.sh python "$PWD/scripts/pin_alpine/smoke.py" --out results/pin_alpine/smoke/smoke.json
Exit status 1 if any check fails.
"""
import argparse
import importlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))

PINS = {  # upstream environment.yml (C21 and the packages on the evaluation path)
    "torch": "2.2.1", "transformers": "4.32.0", "tokenizers": "0.13.3", "bitsandbytes": "0.43.0",
    "peft": "0.9.0", "pysdd": "0.2.11", "accelerate": "0.28.0", "huggingface-hub": "0.21.4",
    "safetensors": "0.4.2", "sentencepiece": "0.2.0", "numpy": "1.26.4", "scikit-learn": "1.4.1.post1",
    "datasets": "2.18.0", "gdown": "5.1.0", "torchvision": "0.17.1", "torchaudio": "2.2.1",
}
PYTHON = "3.10.13"


def check_versions():
    got = {"python": platform.python_version()}
    for pkg in PINS:
        try:
            got[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            got[pkg] = None
    # conda builds report local version tags (for example 2.2.1 or 2.2.1+cu118); compare the public part
    bad = {k: (v, PINS.get(k, PYTHON)) for k, v in got.items()
           if (v or "").split("+")[0] != PINS.get(k, PYTHON)}
    return {"installed": got, "mismatches": bad, "pass": not bad}


def check_cuda():
    import torch

    out = {
        "torch_version": torch.__version__, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available(),
        "arch_list": torch.cuda.get_arch_list(),
    }
    if torch.cuda.is_available():
        out["device_count"] = torch.cuda.device_count()
        out["device_name"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        out["total_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    try:
        out["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,mig.mode.current", "--format=csv,noheader"],
            text=True).strip()
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi"] = f"unavailable ({e})"
    out["pass"] = (out["cuda_available"] and out["torch_cuda"] == "11.8" and "sm_80" in out["arch_list"]
                   and out.get("capability") == [8, 0])
    return out


def check_matmul():
    import torch

    torch.manual_seed(1337)
    a = torch.randn(4096, 4096)
    b = torch.randn(4096, 4096)
    ref = (a.double() @ b.double())
    out = {}
    for name, dt, tol in (("fp32", torch.float32, 1e-3), ("bf16", torch.bfloat16, 5e-2)):
        torch.cuda.synchronize()
        t0 = time.time()
        c = (a.to("cuda", dt) @ b.to("cuda", dt)).double().cpu()
        torch.cuda.synchronize()
        rel = ((c - ref).norm() / ref.norm()).item()
        out[name] = {"rel_err_vs_cpu_f64": rel, "tol": tol, "s": round(time.time() - t0, 3), "pass": rel < tol}
    out["tf32_matmul_allowed"] = torch.backends.cuda.matmul.allow_tf32
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def check_bnb():
    import torch
    import bitsandbytes as bnb
    import bitsandbytes.functional as F

    torch.manual_seed(1337)
    lin = bnb.nn.Linear4bit(1024, 1024, bias=False, compute_dtype=torch.bfloat16, compress_statistics=True,
                            quant_type="nf4")
    lin = lin.to("cuda")  # quantizes the weight on transfer
    x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
    y = lin(x)
    w = F.dequantize_4bit(lin.weight.data, lin.weight.quant_state).to(torch.bfloat16)
    ref = x @ w.t()
    rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
    return {"bnb_version": bnb.__version__, "out_dtype": str(y.dtype), "rel_err_vs_dequantized": rel,
            "pass": rel < 2e-2 and y.dtype == torch.bfloat16}


def check_pysdd():
    from pysdd.sdd import SddManager, Vtree

    vtree = Vtree(var_count=2, var_order=[1, 2], vtree_type="balanced")
    mgr = SddManager.from_vtree(vtree)
    a, b = mgr.vars
    f = (~a) | b
    models = [dict(m) for m in f.models()]
    return {"model_count": int(f.model_count()), "models": models,
            "pysdd_file": importlib.import_module("pysdd").__file__, "pass": int(f.model_count()) == 3}


def _conda_record(name):
    """conda-meta record of an installed conda package: version, build, channel."""
    import glob

    hits = glob.glob(os.path.join(os.environ.get("CONDA_PREFIX", ""), "conda-meta", f"{name}-[0-9]*.json"))
    if not hits:
        return None
    meta = json.loads(Path(hits[0]).read_text())
    return {"version": meta.get("version"), "build": meta.get("build"), "channel": meta.get("channel")}


def check_provenance():
    """Where the CPU BLAS and the GPU libraries come from (D24): numpy's runtime BLAS must be
    mkl 2020.4 (threadpoolctl reads the loaded library), torch must report CUDA 11.8 and cuDNN 8700,
    and the cuBLAS that torch maps into the process after a GPU matmul must be the nvidia-channel
    libcublas 11.11.3.6 in the env."""
    import numpy as np
    import torch
    from threadpoolctl import threadpool_info

    blas = [{k: d.get(k) for k in ("internal_api", "version", "filepath")} for d in threadpool_info()
            if d.get("user_api") == "blas"]
    a = torch.randn(256, 256, device="cuda")
    (a @ a).sum().item()  # loads cuBLAS
    with open("/proc/self/maps") as f:
        maps = sorted({line.split()[-1] for line in f if "libcublas" in line or "libcudnn" in line})
    prefix = os.environ.get("CONDA_PREFIX", "")
    rec = {
        "numpy_blas_runtime": blas,
        "mkl_conda": _conda_record("mkl"),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "mapped_cublas_cudnn": maps,
        "libcublas_conda": _conda_record("libcublas"),
        "pytorch_conda": _conda_record("pytorch"),
        "numpy_version": np.__version__,
    }
    cublas_maps = [m for m in maps if "libcublas" in m]
    rec["pass"] = (
        # mkl 2020.4 reports its runtime version as 2020.0.4
        any(b["internal_api"] == "mkl" and str(b["version"]) in ("2020.0.4", "2020.4") for b in blas)
        and (rec["mkl_conda"] or {}).get("version") == "2020.4"
        and rec["torch_cuda"] == "11.8" and rec["cudnn"] == 8700
        and bool(cublas_maps) and all(m.startswith(prefix + "/") for m in cublas_maps)
        and (rec["libcublas_conda"] or {}).get("version") == "11.11.3.6"
        and "nvidia" in str((rec["libcublas_conda"] or {}).get("channel"))
        and "pytorch" in str((rec["pytorch_conda"] or {}).get("channel"))
    )
    return rec


def check_upstream():
    mods = {}
    for m in ("utils.constraints", "models.loco.model", "models.loco.trainer"):
        mod = importlib.import_module(m)
        mods[m] = mod.__file__
    return {"modules": mods, "pass": all("loco-llm" in p for p in mods.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output JSON, repo-relative")
    args = ap.parse_args()
    rec = {"check": "PIN-ALPINE-smoke", "machine": os.environ.get("LOCO_MACHINE"),
           "env_lock": os.environ.get("LOCO_ENV_LOCK"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "hostname": platform.node(), "conda_prefix": os.environ.get("CONDA_PREFIX"), "checks": {}}
    for name, fn in (("versions", check_versions), ("cuda", check_cuda), ("matmul", check_matmul),
                     ("bnb", check_bnb), ("provenance", check_provenance), ("pysdd", check_pysdd), ("upstream", check_upstream)):
        try:
            rec["checks"][name] = fn()
        except Exception:  # noqa: BLE001
            rec["checks"][name] = {"pass": False, "error": traceback.format_exc()}
        print(f"[smoke] {name}: {'PASS' if rec['checks'][name]['pass'] else 'FAIL'} {json.dumps(rec['checks'][name], default=str)}")
    rec["pass"] = all(c["pass"] for c in rec["checks"].values())
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(f"[smoke] overall {'PASS' if rec['pass'] else 'FAIL'}; wrote {out}")
    sys.exit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
