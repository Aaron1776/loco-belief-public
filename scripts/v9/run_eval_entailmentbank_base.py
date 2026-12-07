"""V9: run upstream scripts/experiments/eval_entailmentbank.py against the base model.

The upstream script runs at module level and loads an unreleased checkpoint
(checkpoints/implication_20240517-135825_Llama-2-7b-hf.pth.tar, L72 to 75). Shim S-eb-ckpt:
read the upstream source, check that those four lines occur exactly once, replace them with a
print, and execute the result as __main__. Nothing else changes (the same edit is stored as
patches/v9_eval_entailmentbank_base_model.diff). Everything else is as released: 4-bit load,
prepare_model_for_kbit_training, LoRA wrapper, pad = eos with right padding, batch 8,
generate(max_new_tokens=4) with no sampling arguments (so the model's generation_config applies),
random.seed(1337) and no torch seed.

Run via scripts/upstream_env.sh (D12) with an absolute path; stdout is the upstream printout
(prompt and answer tuples, "# trues", "Score"), followed by one JSON line of runtime settings
prefixed "[v9] runtime". Flag --gen-pad-from-tokenizer adds shim S-gen-pad (default off). The upstream data path data/entailmentbank/test.jsonl resolves through
the wrapper's data symlink.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
UPSTREAM = REPO / "third_party" / "loco-llm" / "scripts" / "experiments" / "eval_entailmentbank.py"

CHECKPOINT_BLOCK = (
    'chkp_path = "checkpoints/implication_20240517-135825_Llama-2-7b-hf.pth.tar"\n'
    'checkpoint = torch.load(chkp_path, map_location="cpu")\n'
    "model.load_state_dict(checkpoint['state_dict'])\n"
    'print(f"[-] Model checkpoint loaded: {chkp_path}")\n'
)
REPLACEMENT = 'print("[v9 shim S-eb-ckpt] checkpoint load (upstream L72 to 75) skipped: base model")\n'

# S-gen-pad (flag --gen-pad-from-tokenizer, default off): one line inserted after upstream L70.
# The script's generate (L30) passes no pad_token_id, so rows that emit EOS early are filled with
# generation_config.pad_token_id = 32000, outside the 32,000-row embedding (verification V10).
LOADED_LINE = 'print("[-] Model loaded")\n'
GEN_PAD_LINE = ('model.get_base_model().generation_config.pad_token_id = tokenizer.pad_token_id; '
                'print(f"[v9 shim S-gen-pad] generation_config.pad_token_id -> {tokenizer.pad_token_id}")\n')


def patched_source(gen_pad=False):
    src = UPSTREAM.read_text()
    n = src.count(CHECKPOINT_BLOCK)
    if n != 1:
        raise SystemExit(f"[v9] expected the checkpoint block exactly once in {UPSTREAM}, found {n}")
    src = src.replace(CHECKPOINT_BLOCK, REPLACEMENT)
    if gen_pad:
        if src.count(LOADED_LINE) != 1:
            raise SystemExit(f"[v9] expected {LOADED_LINE!r} exactly once")
        src = src.replace(LOADED_LINE, LOADED_LINE + GEN_PAD_LINE)
    return src


def main():
    gen_pad = "--gen-pad-from-tokenizer" in sys.argv[1:]
    src = patched_source(gen_pad)
    ns = {"__name__": "__main__", "__file__": str(UPSTREAM)}
    exec(compile(src, str(UPSTREAM), "exec"), ns)  # noqa: S102  (upstream script, one documented edit)
    import torch

    model, tok = ns["model"], ns["tokenizer"]
    gc = model.generation_config
    info = {
        "model_class": type(model).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "padding_side": tok.padding_side, "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
        "generation_config": {k: getattr(gc, k, None) for k in ("do_sample", "temperature", "top_p", "top_k", "pad_token_id", "eos_token_id", "use_cache")},
        "torch_initial_seed": torch.initial_seed(),
        "n_statements": len(ns["X"]),
        "shims": {"S-eb-ckpt": True, "S-gen-pad": gen_pad},
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    }
    print("[v9] runtime " + json.dumps(info))


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    main()
