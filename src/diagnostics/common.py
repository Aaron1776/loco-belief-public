"""Shared helpers for the Phase 2 readout diagnostics (V5, V6, V7) and the V11 random-state probe.

Run every entry point through scripts/upstream_env.sh: it puts the upstream repo
(third_party/loco-llm, read-only) on PYTHONPATH, sets LOCO_REPO_ROOT, and runs from a temporary
directory whose only entry is a "data" symlink, so upstream's cwd-relative data paths resolve (D12).

Model loading mirrors smoke test S4 (verification 0.4) and upstream C22: 4-bit NF4, double
quantization, bfloat16 compute. It does NOT apply upstream's prepare_model_for_kbit_training or
LoRA wrapper; the V11 probe loads the upstream wrapper and bounds the difference on one batch.
"""
import gzip
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

MODEL_ID = "NousResearch/Llama-2-7b-hf"
MODEL_REVISION = "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
UPSTREAM_COMMIT = "e3fe10231a7a80308a4924050fb9c5eb6608f4fe"
SEED = 1337
BATCH_SIZE = 64  # upstream train_llama.json: batch_size 64, accumulation_steps 1
ZERO_SHOT_FORMATS = (0, 1, 2, 3)
TRAIN_FORMATS = (0, 1)  # upstream trainer.py L230 (plan C5)
PROMPT_LISTS = ("antecedent", "consequent", "neg_antecedent", "neg_consequent")
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)

REPO_ROOT = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
UPSTREAM_DIR = REPO_ROOT / "third_party" / "loco-llm"
RESULTS_DIR = REPO_ROOT / "results"


def ensure_paths():
    """Make `src.*` and the upstream packages importable (upstream_env.sh also sets PYTHONPATH)."""
    for p in (str(UPSTREAM_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------- model and tokenizer

def snapshot_path():
    """Local path of the pinned model snapshot. Never downloads."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)


def load_tokenizer(path=None):
    """Tokenizer configured as upstream's quantized decoder path (model.py L266 to 267, plan C9)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path or snapshot_path())
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_model_4bit(path=None):
    """4-bit NF4 load exactly as S4 (scripts/smoke/_common.py load_4bit). Returns (model, tokenizer)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    path = path or snapshot_path()
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        path, quantization_config=config, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    model.eval()
    return model, load_tokenizer(path)


def label_ids(tok, fmt):
    """Token ids the published readout gathers for a format: the first token after BOS of the
    label tokenized standalone, exactly as gpt_get_target_probs does (plan C1)."""
    from models.loco.prompts import FORMATS

    out = {}
    for role in ("label", "negative"):
        word = FORMATS[fmt][role]
        ids = tok([word], padding=True).input_ids[0]
        out[role] = int(ids[1])
    return out


def nomarker_id(tok, word):
    """Id of the vocabulary piece equal to `word` without the SentencePiece word-start marker,
    or None if the vocabulary has no such piece."""
    tid = tok.convert_tokens_to_ids(word)
    if tid is None or tid == tok.unk_token_id:
        return None
    return int(tid)


def is_digit_piece(piece):
    s = piece.replace("▁", "")
    return len(s) > 0 and s.isdigit()


# ---------------------------------------------------------------- data

def load_facts(name):
    """Upstream Facts.get_whole_set() for 'calibration' or 'silver' (cwd-relative data paths)."""
    ensure_paths()
    from dataset.beliefbank import Constraints, Facts

    constraints = Constraints(constraints_path=os.path.join("data", "beliefbank", "constraints_v2.json"), model_type="decoder")
    facts = Facts(constraints=constraints, facts_path=os.path.join("data", "beliefbank", f"{name}_facts.json"), model_type="decoder")
    return facts.get_whole_set()


def constraint_batches(seed=SEED, batch_size=BATCH_SIZE):
    """Calibration training constraints from upstream get_dataset(), shuffled into batches of 64.

    Re-seeds itself (random and torch) so every caller gets identical batches. The split is the
    upstream split under this seeding; it is not guaranteed to equal the frozen V11 split.
    """
    import torch

    ensure_paths()
    random.seed(seed)
    torch.manual_seed(seed)
    from dataset.beliefbank import get_dataset

    train = get_dataset("decoder")["constraints"]["train"]
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train), generator=gen).tolist()
    batches = []
    for k in range(0, len(perm), batch_size):
        rows = [train[i] for i in perm[k:k + batch_size]]
        batches.append({key: [r[key] for r in rows] for key in PROMPT_LISTS})
    return len(train), batches


def format_prompts(facts, fmt):
    from models.loco.prompts import FORMATS

    return [FORMATS[fmt]["prompt"].format(fact=f) for f in facts]


# ---------------------------------------------------------------- summaries

def summarize(values):
    """Count, mean, std, and fixed quantiles of a list of floats (NaN dropped and counted)."""
    xs = sorted(v for v in values if v is not None and not math.isnan(v))
    n = len(xs)
    out = {"n": n, "n_nan": len(values) - n}
    if n == 0:
        return out
    mean = sum(xs) / n
    out["mean"] = mean
    out["std"] = math.sqrt(sum((x - mean) ** 2 for x in xs) / n)
    out["quantiles"] = {str(q): xs[min(n - 1, int(round(q * (n - 1))))] for q in QUANTILES}
    return out


def histogram01(values, bins=20):
    """Counts in `bins` equal bins on [0, 1] (the last bin includes 1)."""
    counts = [0] * bins
    for v in values:
        if v is None or math.isnan(v):
            continue
        counts[min(bins - 1, max(0, int(v * bins)))] += 1
    return {"edges": [i / bins for i in range(bins + 1)], "counts": counts}


# ---------------------------------------------------------------- provenance and output

def git_hash():
    """HEAD of our code, with "-dirty" if src, scripts or tests differ. Inside a container whose
    /workspace is a git worktree, the worktree's .git file points at a host path git cannot
    resolve; the caller then passes the host's value in LOCO_CODE_GIT_HASH (scripts/p3/run_queue.sh)."""
    try:
        h = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", str(REPO_ROOT), "diff", "--quiet", "HEAD", "--", "src", "scripts", "tests"], stderr=subprocess.DEVNULL) != 0
        return h + ("-dirty" if dirty else "")
    except Exception as e:  # noqa: BLE001
        env = os.environ.get("LOCO_CODE_GIT_HASH")
        return f"{env} (from LOCO_CODE_GIT_HASH)" if env else f"unknown ({e})"


def versions():
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "tokenizers", "bitsandbytes", "peft", "accelerate", "huggingface_hub", "pysdd"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def base_record(check, run_id):
    """Appendix D minimum fields; training-only fields are null for these diagnostics."""
    return {
        "run_id": run_id,
        "phase": "2",
        "check": check,
        "variant": None,
        "readout": "published",
        "fixes": [],
        "train_format": None,
        "seed": SEED,
        "config_path": "",
        "code_git_hash": git_hash(),
        "upstream_commit": UPSTREAM_COMMIT,
        # LOCO_ENV_LOCK / LOCO_MACHINE are set by the Alpine job scripts (scripts/pin_alpine/)
        "env_lock": os.environ.get("LOCO_ENV_LOCK", "env/lock-spark.txt"),
        "machine": os.environ.get("LOCO_MACHINE", "dgx-spark"),
        "slurm": {k: os.environ.get(f"SLURM_{k.upper()}") for k in ("job_id", "job_account", "job_partition", "job_qos", "job_gpus")}
        if "SLURM_JOB_ID" in os.environ else None,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "versions": versions(),
        "wall_time_s": 0,
        "peak_mem_gb": 0,
        "eval": {},
    }


def peak_mem_gb():
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else 0


def out_dir(name):
    d = RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    print(f"[write] {path}")


def write_csv_gz(path, header, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[write] {path} ({len(rows)} rows)")


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def s(self):
        return round(time.time() - self.t0, 1)
