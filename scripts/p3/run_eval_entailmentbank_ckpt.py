"""3.3-EB: run upstream scripts/experiments/eval_entailmentbank.py with a Phase 3 checkpoint.

Generalizes scripts/v9/run_eval_entailmentbank_base.py (V9). The upstream script runs at module
level and loads an unreleased .pth.tar state dict into the LoRA-wrapped 4-bit model (L72 to 75).
Three in-memory edits, none of which touches the submodule:
  S-eb-ckpt   L72 to 75 (torch.load of the .pth.tar and model.load_state_dict) are replaced by one
              line calling _p3_load_adapter(model, <dir>), which checks that the checkpoint's
              adapter_config.json equals the LoraConfig the script built (L62 to 68: r 128, alpha 16,
              dropout 0.05, bias none, CAUSAL_LM, find_all_linear_names), copies the adapter
              weights into that wrapper with peft's set_peft_model_state_dict (adapter "default"),
              stops if any adapter key is missing or unexpected, and compares every tensor of
              adapter_model.safetensors with the model's parameter afterwards. This is the closest
              released-code analogue of the upstream load_state_dict into the already-wrapped model.
  S-gen-pad   (flag --gen-pad-from-tokenizer, default off) one line after L70 setting the
              generation pad id to the tokenizer's (2, eos), as V9 (V10 crash on pad id 32000).
  ours        (--variant ours) the prompt string (L82) uses "yes" and "no" in place of "true" and
              "false", and the scoring substring (L88) is "yes" in place of "true". Same statements,
              same batches of 8, same decoding. Everything from this variant is labeled "ours" (U7).
  F3          (Phase 4, flag --fix-f3, default off) L59 `tokenizer.padding_side = "right"` becomes
              "left", so generate continues each prompt after its last real token (src/fixes F3; the
              script tokenizes and generates in one place, get_beliefs L29 to 30).
  F7          (Phase 4, flag --fix-f7) the S-gen-pad edit under its fix id (src/fixes F7, D27).
Everything else is as released: 4-bit NF4, prepare_model_for_kbit_training, pad = eos with right
padding, batch 8, generate(max_new_tokens=4) with no sampling arguments (the snapshot's
generation_config applies), random.seed(1337), no torch seed.

The exact edits are stored as patches/p3_eval_entailmentbank_ckpt.diff (released variant) and
patches/p3_eval_entailmentbank_ours_yesno.diff (ours), regenerated with --print-patch and checked
by tests/test_p3_eb_patch.py. The Phase 4 edits are stored as patches/p4_eval_entailmentbank_left_pad.diff
(--fix-f3 --fix-f7 --print-patch) and checked by tests/test_p4_generation.py.

Run via scripts/upstream_env.sh (D12) with an absolute script path:
  scripts/upstream_env.sh python /workspace/scripts/p3/run_eval_entailmentbank_ckpt.py \
      --checkpoint checkpoints/epoch-4-implication_Llama-2-7b-hf --variant released --gen-pad-from-tokenizer
stdout is the upstream printout (prompt and answer tuples, "# trues", "Score") followed by one JSON
line prefixed "[p3-eb] runtime". Summarize with scripts/v9/summarize.py (--labels yes no for ours).
"""
import argparse
import difflib
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))
from src.diagnostics.released_eval import checkpoint_files, lora_config_mismatches, sha256_file, verify_adapter_weights  # noqa: E402

UPSTREAM = REPO / "third_party" / "loco-llm" / "scripts" / "experiments" / "eval_entailmentbank.py"
UPSTREAM_REL = "scripts/experiments/eval_entailmentbank.py"

CHECKPOINT_BLOCK = (
    'chkp_path = "checkpoints/implication_20240517-135825_Llama-2-7b-hf.pth.tar"\n'
    'checkpoint = torch.load(chkp_path, map_location="cpu")\n'
    "model.load_state_dict(checkpoint['state_dict'])\n"
    'print(f"[-] Model checkpoint loaded: {chkp_path}")\n'
)
CHECKPOINT_REPLACEMENT = ('_p3_checkpoint_info = _p3_load_adapter(model, _p3_checkpoint); '
                          'print(f"[p3 shim S-eb-ckpt] upstream L72 to 75 replaced: adapter {_p3_checkpoint} loaded into the LoRA wrapper")\n')
LOADED_LINE = 'print("[-] Model loaded")\n'
GEN_PAD_LINE = ('model.get_base_model().generation_config.pad_token_id = tokenizer.pad_token_id; '
                'print(f"[p3 shim S-gen-pad] generation_config.pad_token_id -> {tokenizer.pad_token_id}")\n')
PROMPT_RELEASED = 'prompt = "You can answer only with \\"true\\" or \\"false\\". Is the following statement true? Statement: {s}. Answer: "\n'
PROMPT_OURS = 'prompt = "You can answer only with \\"yes\\" or \\"no\\". Is the following statement true? Statement: {s}. Answer: "\n'
SCORE_RELEASED = '    answers = [int("true" in a.split("Answer:")[1].lower()) for a in answers]\n'
PADDING_RIGHT = 'tokenizer.padding_side = "right"\n'
PADDING_LEFT = 'tokenizer.padding_side = "left"\n'
SCORE_OURS = '    answers = [int("yes" in a.split("Answer:")[1].lower()) for a in answers]\n'
LABELS = {"released": ["true", "false"], "ours": ["yes", "no"]}


def _replace_once(src, old, new, what):
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"[p3-eb] expected {what} exactly once in {UPSTREAM}, found {n}")
    return src.replace(old, new)


def patched_source(variant="released", gen_pad=False, upstream_src=None, left_pad=False):
    src = UPSTREAM.read_text() if upstream_src is None else upstream_src
    src = _replace_once(src, CHECKPOINT_BLOCK, CHECKPOINT_REPLACEMENT, "the checkpoint block (L72 to 75)")
    if left_pad:
        src = _replace_once(src, PADDING_RIGHT, PADDING_LEFT, "the padding side (L59)")
    if gen_pad:
        src = _replace_once(src, LOADED_LINE, LOADED_LINE + GEN_PAD_LINE, "the model-loaded print (L70)")
    if variant == "ours":
        src = _replace_once(src, PROMPT_RELEASED, PROMPT_OURS, "the prompt string (L82)")
        src = _replace_once(src, SCORE_RELEASED, SCORE_OURS, "the scoring line (L88)")
    elif variant != "released":
        raise SystemExit(f"[p3-eb] unknown variant {variant}")
    return src


def unified_patch(variant, gen_pad=True, upstream_src=None, left_pad=False):
    """The in-memory edits as a unified diff with a short header (stored under patches/)."""
    a = (UPSTREAM.read_text() if upstream_src is None else upstream_src).splitlines(keepends=True)
    b = patched_source(variant, gen_pad, upstream_src, left_pad).splitlines(keepends=True)
    header = [
        f"Fix F3 (left padding for generation) and fix F7 (generation pad id), with shim S-eb-ckpt{' and the ours [yes, no] variant' if variant == 'ours' else ''} (4.3-EB, D27).\n",
        f"Documentation of the edits scripts/p3/run_eval_entailmentbank_ckpt.py applies in memory to\n",
        f"upstream {UPSTREAM_REL} at e3fe102 with --variant {variant}\n",
        "--fix-f3 --fix-f7. The submodule itself is never modified. _p3_load_adapter is the\n",
        "runner's load_adapter_into_peft (adapter-config check, set_peft_model_state_dict, key and\n",
        "tensor verification); _p3_checkpoint is the adapter directory given by --checkpoint.\n",
        "\n",
    ] if left_pad else [
        f"Shims S-eb-ckpt, S-gen-pad{' and the ours [yes, no] variant' if variant == 'ours' else ''} (3.3-EB, D21).\n",
        f"Documentation of the edits scripts/p3/run_eval_entailmentbank_ckpt.py applies in memory to\n",
        f"upstream {UPSTREAM_REL} at e3fe102 with --variant {variant}\n",
        "--gen-pad-from-tokenizer. The submodule itself is never modified. _p3_load_adapter is the\n",
        "runner's load_adapter_into_peft (adapter-config check, set_peft_model_state_dict, key and\n",
        "tensor verification); _p3_checkpoint is the adapter directory given by --checkpoint.\n",
        "\n",
    ]
    return "".join(header) + "".join(difflib.unified_diff(a, b, f"a/{UPSTREAM_REL}", f"b/{UPSTREAM_REL}"))


def load_adapter_into_peft(model, ckpt):
    """S-eb-ckpt: adapter weights into the PEFT wrapper the upstream script built (see module doc)."""
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    d, cfg, weights = checkpoint_files(ckpt)
    own = model.peft_config["default"]
    bad = lora_config_mismatches(cfg, own)
    if bad:
        raise SystemExit(f"[p3-eb] checkpoint adapter_config differs from the script's LoraConfig: {bad}")
    res = set_peft_model_state_dict(model, load_file(str(weights)), adapter_name="default")
    missing = [k for k in res.missing_keys if "lora_" in k and ".default" in k]  # the filter PeftModel.load_adapter applies
    if missing or res.unexpected_keys:
        raise SystemExit(f"[p3-eb] adapter load incomplete: missing {missing[:3]} unexpected {list(res.unexpected_keys)[:3]}")
    info = {"path": ckpt, "resolved": str(d), "method": "peft-state-dict", "adapter_config": cfg,
            "adapter_config_sha256": sha256_file(d / "adapter_config.json"),
            "adapter_model_sha256": sha256_file(weights), "adapter_model_bytes": weights.stat().st_size,
            "missing_adapter_keys": 0, "unexpected_keys": 0}
    info.update(verify_adapter_weights(model, weights))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="adapter directory (repo-relative or absolute)")
    ap.add_argument("--variant", choices=["released", "ours"], default="released")
    ap.add_argument("--gen-pad-from-tokenizer", action="store_true", help="shim S-gen-pad (default off: as released)")
    ap.add_argument("--print-patch", action="store_true", help="print the unified diff of the edits and exit (no model)")
    ap.add_argument("--fix-f3", action="store_true", help="fix F3: left padding (L59), default off")
    ap.add_argument("--fix-f7", action="store_true", help="fix F7: generation pad id from the tokenizer (the S-gen-pad edit), default off")
    ap.add_argument("--check", default="3.3-EB", help="check id written to the runtime line")
    args = ap.parse_args(argv)
    gen_pad = args.gen_pad_from_tokenizer or args.fix_f7
    fixes = [f for f, on in (("F3", args.fix_f3), ("F7", args.fix_f7)) if on]
    if args.print_patch:
        sys.stdout.write(unified_patch(args.variant, gen_pad, left_pad=args.fix_f3))
        return
    if not args.checkpoint:
        raise SystemExit("[p3-eb] --checkpoint is required")
    checkpoint_files(args.checkpoint)  # fail before the model loads if the directory is wrong
    src = patched_source(args.variant, gen_pad, left_pad=args.fix_f3)
    ns = {"__name__": "__main__", "__file__": str(UPSTREAM),
          "_p3_load_adapter": load_adapter_into_peft, "_p3_checkpoint": args.checkpoint}
    exec(compile(src, str(UPSTREAM), "exec"), ns)  # noqa: S102  (upstream script, documented edits)
    import torch

    model, tok = ns["model"], ns["tokenizer"]
    gc = model.generation_config
    info = {
        "check": args.check, "variant": args.variant, "labels": LABELS[args.variant], "prompt": ns["prompt"],
        "checkpoint": ns["_p3_checkpoint_info"],
        "model_class": type(model).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "padding_side": tok.padding_side, "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
        "generation_config": {k: getattr(gc, k, None) for k in ("do_sample", "temperature", "top_p", "top_k", "pad_token_id", "eos_token_id", "use_cache")},
        "torch_initial_seed": torch.initial_seed(),
        "n_statements": len(ns["X"]),
        "shims": {"S-eb-ckpt": "peft-state-dict", "S-gen-pad": args.gen_pad_from_tokenizer, "ours_yesno": args.variant == "ours"},
        "fixes": fixes,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else 0,
    }
    print("[p3-eb] runtime " + json.dumps(info))


if __name__ == "__main__":
    main()
