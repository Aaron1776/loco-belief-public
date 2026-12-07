"""Phase 1.3 on Alpine: fetch NousResearch/Llama-2-7b-hf at 8efe6c9b (D16) into HF_HOME and verify it.

Steps:
  1. Ask the Hub which commit `main` points to; stop unless it is the pinned revision. The download
     uses revision "main" on purpose: upstream QA() loads the model by name with no revision, and
     offline that needs refs/main in the cache, which a download pinned by sha does not write (V2).
  2. snapshot_download(revision="main") restricted to *.safetensors, *.json and tokenizer.model
     (the file set of the Spark cache, verification 1.3: no .bin shards).
  3. Check refs/main, the snapshot directory name, and the sha256 of both shards against V2.
  4. sha256 and size of every snapshot file (for comparison with the Spark cache).
  5. Offline reload of the tokenizer and config by name, as upstream does, with HF_HUB_OFFLINE=1,
     logging pad token, padding side and generation_config pad id (V10 open question 2, CPU only).

Usage (env activated, HF_HOME set by scripts/pin_alpine/env.sh):
  python scripts/pin_alpine/fetch_model.py --out results/pin_alpine/model_check.json
  python scripts/pin_alpine/fetch_model.py --verify-only --out ...   # steps 3 to 5 on an existing cache
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL_ID = "NousResearch/Llama-2-7b-hf"
REVISION = "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
SHARD_SHA256 = {  # verification V2 (identical in the NousResearch and Meta repos)
    "model-00001-of-00002.safetensors": "4ec71fd53e99766de38f24753b30c9e8942630e9e576a1ba27b0ec531e87be41",
    "model-00002-of-00002.safetensors": "41780b5dac322ac35598737e99208d90bdc632a1ba3389ebedbb46a1d8385a7f",
}
PATTERNS = ["*.safetensors", "*.json", "tokenizer.model"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def offline_reload():
    """Upstream's load path for the tokenizer and generation config, by name, offline. Runs in a
    child process so HF_HUB_OFFLINE is read at import time."""
    code = (
        "import json, transformers as t\n"
        f"tok = t.AutoTokenizer.from_pretrained('{MODEL_ID}')\n"
        f"gc = t.GenerationConfig.from_pretrained('{MODEL_ID}')\n"
        f"cfg = t.AutoConfig.from_pretrained('{MODEL_ID}')\n"
        "print(json.dumps({'transformers': t.__version__, 'tokenizer_class': type(tok).__name__,\n"
        " 'padding_side': tok.padding_side, 'pad_token': tok.pad_token, 'pad_token_id': tok.pad_token_id,\n"
        " 'eos_token_id': tok.eos_token_id, 'bos_token_id': tok.bos_token_id, 'len_tokenizer': len(tok),\n"
        " 'generation_config_pad_token_id': gc.pad_token_id, 'config_vocab_size': cfg.vocab_size,\n"
        " 'answer_prompt_ids': tok(['Answer: ']).input_ids[0], 'true_ids': tok(['true']).input_ids[0]}))\n"
    )
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    r = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)
    if r.returncode:
        return {"error": r.stderr[-4000:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output JSON, repo-relative")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    import huggingface_hub as hh

    rec = {"model": MODEL_ID, "pinned_revision": REVISION, "hf_home": os.environ.get("HF_HOME"),
           "huggingface_hub": hh.__version__, "patterns": PATTERNS}
    assert rec["hf_home"] and not rec["hf_home"].startswith("/home"), "HF_HOME must be on /projects or /scratch"
    if not args.verify_only:
        main_sha = hh.HfApi().model_info(MODEL_ID, revision="main").sha
        rec["hub_main_sha"] = main_sha
        if main_sha != REVISION:
            raise SystemExit(f"Hub main is {main_sha}, not the pinned {REVISION}; stopping (ask before using another revision)")
        rec["snapshot"] = hh.snapshot_download(MODEL_ID, revision="main", allow_patterns=PATTERNS)
    else:
        rec["snapshot"] = hh.snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    snap = Path(rec["snapshot"])
    refs_main = snap.parent.parent / "refs" / "main"
    rec["refs_main"] = refs_main.read_text().strip() if refs_main.exists() else None
    rec["snapshot_dir_is_pinned"] = snap.name == REVISION
    files = {}
    for p in sorted(snap.iterdir()):
        files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    rec["files"] = files
    rec["total_bytes"] = sum(v["bytes"] for v in files.values())
    rec["shards_match_v2"] = {k: files.get(k, {}).get("sha256") == v for k, v in SHARD_SHA256.items()}
    rec["offline_reload"] = offline_reload()
    rec["pass"] = (rec["refs_main"] == REVISION and rec["snapshot_dir_is_pinned"]
                   and all(rec["shards_match_v2"].values()) and "error" not in rec["offline_reload"])
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("refs_main", "snapshot_dir_is_pinned", "shards_match_v2", "total_bytes",
                                          "offline_reload", "pass")}, indent=1))
    sys.exit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
