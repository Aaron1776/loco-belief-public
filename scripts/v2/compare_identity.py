"""V2 model identity check: compare two local Hugging Face model snapshots.

Compares, without loading a model:
  1. tokenizer files byte-wise (sha256), with a key-level diff for JSON files;
  2. config.json and generation_config.json field by field;
  3. every weight tensor by name, regardless of how the tensors are sharded,
     using the sha256 of each tensor's raw bytes plus its dtype and shape;
  4. the sha256 of each whole weight shard file (cross-check).

Runs on CPU. Writes files_and_config.json, tensor_hashes.csv and summary.json
to --out. See IMPLEMENTATION_PLAN.md section 6, check V2.

Example:
  python scripts/v2/compare_identity.py \
      --a /hf_cache/hub/models--NousResearch--Llama-2-7b-hf/snapshots/<rev> \
      --b /hf_cache/hub/models--meta-llama--Llama-2-7b-hf/snapshots/<rev> \
      --label-a nous --label-b meta --out results/v2 --code-git-hash <hash>
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
from safetensors import safe_open

TOKENIZER_FILES = [
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]
CONFIG_FILES = ["config.json", "generation_config.json"]
UPSTREAM_COMMIT = "e3fe10231a7a80308a4924050fb9c5eb6608f4fe"
MAX_JSON_DIFFS = 200  # cap on listed JSON differences per file
CHUNK = 16 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def json_diff(a, b, path: str = "") -> list[dict]:
    """List differences between two parsed JSON values, recursing into dicts.

    Lists are compared as a whole; if they differ, the first differing index
    and both lengths are reported rather than every element.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b), key=str):
            sub = f"{path}.{key}" if path else str(key)
            if key not in a:
                out.append({"key": sub, "kind": "only_in_b", "b": b[key]})
            elif key not in b:
                out.append({"key": sub, "kind": "only_in_a", "a": a[key]})
            else:
                out.extend(json_diff(a[key], b[key], sub))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if a == b:
            return []
        first = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        return [{"key": path, "kind": "list_differs", "len_a": len(a),
                 "len_b": len(b), "first_diff_index": first}]
    if a == b and type(a) is type(b):
        return []
    return [{"key": path, "kind": "value_differs", "a": a, "b": b}]


def compare_file(name: str, dir_a: Path, dir_b: Path) -> dict:
    pa, pb = dir_a / name, dir_b / name
    rec = {"file": name, "present_a": pa.is_file(), "present_b": pb.is_file()}
    if not (rec["present_a"] and rec["present_b"]):
        return rec
    rec["size_a"], rec["size_b"] = pa.stat().st_size, pb.stat().st_size
    rec["sha256_a"], rec["sha256_b"] = sha256_file(pa), sha256_file(pb)
    rec["identical_bytes"] = rec["sha256_a"] == rec["sha256_b"]
    if name.endswith(".json") and not rec["identical_bytes"]:
        diffs = json_diff(json.loads(pa.read_text()), json.loads(pb.read_text()))
        rec["parsed_equal"] = not diffs
        rec["n_json_diffs"] = len(diffs)
        rec["json_diffs"] = diffs[:MAX_JSON_DIFFS]
    return rec


def weight_files(model_dir: Path) -> tuple[str, list[Path]]:
    st = sorted(model_dir.glob("*.safetensors"))
    if st:
        return "safetensors", st
    return "bin", sorted(model_dir.glob("pytorch_model*.bin"))


def tensor_digest(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def hash_tensors(model_dir: Path) -> tuple[str, dict, dict]:
    """Return (format, {tensor_name: record}, {shard_file: sha256})."""
    fmt, files = weight_files(model_dir)
    tensors, shards = {}, {}
    for path in files:
        shards[path.name] = sha256_file(path)
        if fmt == "safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for name in f.keys():
                    t = f.get_tensor(name)
                    tensors[name] = _record(name, t, path.name, tensors)
                    del t
        else:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            for name, t in state.items():
                tensors[name] = _record(name, t, path.name, tensors)
            del state
    return fmt, tensors, shards


def _record(name: str, t: torch.Tensor, shard: str, seen: dict) -> dict:
    if name in seen:
        raise ValueError(f"tensor {name} appears in more than one shard")
    return {"dtype": str(t.dtype).replace("torch.", ""),
            "shape": list(t.shape), "sha256": tensor_digest(t), "shard": shard}


def compare_tensors(ta: dict, tb: dict) -> tuple[list[dict], dict]:
    rows = []
    for name in sorted(set(ta) | set(tb)):
        a, b = ta.get(name), tb.get(name)
        row = {"name": name,
               "dtype_a": a and a["dtype"], "dtype_b": b and b["dtype"],
               "shape_a": a and "x".join(map(str, a["shape"])),
               "shape_b": b and "x".join(map(str, b["shape"])),
               "sha256_a": a and a["sha256"], "sha256_b": b and b["sha256"],
               "shard_a": a and a["shard"], "shard_b": b and b["shard"]}
        if a is None or b is None:
            row["status"] = "only_in_a" if b is None else "only_in_b"
        elif (a["dtype"], a["shape"], a["sha256"]) == (b["dtype"], b["shape"], b["sha256"]):
            row["status"] = "identical"
        else:
            row["status"] = "differs"
        rows.append(row)
    counts = {
        "compared": sum(r["status"] in ("identical", "differs") for r in rows),
        "identical": sum(r["status"] == "identical" for r in rows),
        "differing": sum(r["status"] == "differs" for r in rows),
        "only_in_a": sum(r["status"] == "only_in_a" for r in rows),
        "only_in_b": sum(r["status"] == "only_in_b" for r in rows),
    }
    return rows, counts


def run(dir_a: Path, dir_b: Path, label_a: str, label_b: str, out: Path,
        code_git_hash: str = "unknown") -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)

    files = {
        "a": {"label": label_a, "path": str(dir_a), "revision": dir_a.name},
        "b": {"label": label_b, "path": str(dir_b), "revision": dir_b.name},
        "tokenizer_files": [compare_file(n, dir_a, dir_b) for n in TOKENIZER_FILES],
        "config_files": [compare_file(n, dir_a, dir_b) for n in CONFIG_FILES],
    }
    (out / "files_and_config.json").write_text(json.dumps(files, indent=2) + "\n")

    fmt_a, ta, shards_a = hash_tensors(dir_a)
    fmt_b, tb, shards_b = hash_tensors(dir_b)
    rows, counts = compare_tensors(ta, tb)
    with open(out / "tensor_hashes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["name"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "run_id": f"v2_identity_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}",
        "phase": "2",
        "check": "V2",
        "code_git_hash": code_git_hash,
        "upstream_commit": UPSTREAM_COMMIT,
        "env_lock": "env/lock-spark.txt",
        "machine": "dgx-spark",
        "wall_time_s": round(time.time() - t0, 1),
        # ru_maxrss is in KiB on Linux
        "peak_mem_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
        "v2": {
            "a": {"label": label_a, "revision": dir_a.name, "weight_format": fmt_a,
                  "shard_sha256": shards_a},
            "b": {"label": label_b, "revision": dir_b.name, "weight_format": fmt_b,
                  "shard_sha256": shards_b},
            "shard_files_identical": shards_a == shards_b,
            "tokenizer_files_identical": {
                r["file"]: r.get("identical_bytes") for r in files["tokenizer_files"]},
            "config_files_identical": {
                r["file"]: r.get("identical_bytes") for r in files["config_files"]},
            "tensors": counts,
            "differing_tensors": [r["name"] for r in rows if r["status"] != "identical"],
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", type=Path, required=True, help="first snapshot directory")
    p.add_argument("--b", type=Path, required=True, help="second snapshot directory")
    p.add_argument("--label-a", default="a")
    p.add_argument("--label-b", default="b")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--code-git-hash", default="unknown",
                   help="commit of this repo (the worktree .git is not visible in containers)")
    args = p.parse_args()
    s = run(args.a, args.b, args.label_a, args.label_b, args.out, args.code_git_hash)
    print(json.dumps({k: s["v2"][k] for k in
                      ("tensors", "shard_files_identical", "tokenizer_files_identical",
                       "config_files_identical")}, indent=2))
    print(f"wall_time_s={s['wall_time_s']} peak_mem_gb={s['peak_mem_gb']}")


if __name__ == "__main__":
    main()
