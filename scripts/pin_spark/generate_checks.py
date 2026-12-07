"""Pinned-stack CPU check (c) (D23 track a): upstream infer_fact's generate call on two stacks.

Runs the call infer_fact makes (model.py L310 to 311: tokenizer(quests, padding=True), then
generate(**in_prompts, do_sample=True, top_k=50, top_p=1.0, temperature=1.0, max_new_tokens=4)) on CPU
with the real NousResearch tokenizer and the real generation_config.json of snapshot 8efe6c9b, but a tiny
LlamaForCausalLM (2 layers, hidden 64, vocabulary 32,000) whose weights are set deterministically from
the parameter names, so both stacks hold identical weights. Nothing is downloaded.

Scenarios (each seeded torch.manual_seed(1337) right before generate):
  free          no intervention: sampled ids, to compare the sampling procedure across stacks
  finish_row0   as released, but the logits of batch row 0 at the first step are -inf except EOS, so
                row 0 finishes early while the others continue; records the ids fed to the embedding at
                the next step and any exception (V10 open question 1, on CPU)
  finish_row0_genpad  the same with generation_config.pad_token_id set to the tokenizer's pad id (S-gen-pad)
Each runs with attn_implementation "eager" and "sdpa" requested in the config (transformers 4.32.0 has
only eager attention and ignores the request; the resolved value is recorded).

Also records: the generation config values generate resolves, the logits processors and warpers it builds,
and the source lines of the installed transformers/generation/utils.py that take pad_token_id from the
generation config, fill finished rows, and sample (line numbers cited in the verification entry).

Run via scripts/upstream_env.sh, for example in loco-pin:
  docker exec -u 1000:1000 -w /workspace loco-pin /workspace/scripts/upstream_env.sh \
      python /workspace/scripts/pin_spark/generate_checks.py --stack pinned-hf --out results/pin_spark/cpu
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics import common as C  # noqa: E402

SOURCE_PATTERNS = {
    "pad_from_generation_config": r"pad_token_id\s*=\s*.*generation_config\.pad_token_id|generation_config\._pad_token_tensor|pad_token_tensor\s*=",
    "pad_none_eos_fallback": r"Setting `pad_token_id` to `eos_token_id`",
    "finished_row_fill": r"next_tokens\s*\*\s*unfinished_sequences\s*\+",
    "multinomial": r"torch\.multinomial\(",
    "logits_float_cast": r"next_token_logits\s*=\s*outputs\.logits\[:, -1, :\]",
    "temperature_warper": r"TemperatureLogitsWarper\(",
    "topk_warper": r"TopKLogitsWarper\(",
    "topp_warper": r"TopPLogitsWarper\(",
}


def source_lines():
    import transformers.generation.utils as gu

    path = inspect.getsourcefile(gu)
    lines = Path(path).read_text().splitlines()
    out = {"file": path}
    for k, pat in SOURCE_PATTERNS.items():
        out[k] = [[i + 1, ln.strip()] for i, ln in enumerate(lines) if re.search(pat, ln)]
    return out


def tiny_model(attn):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, max_position_embeddings=512, attn_implementation=attn)
    model = LlamaForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            g = torch.Generator().manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            else:
                std = 0.5 if ("lm_head" in name or "embed_tokens" in name) else 0.1
                p.copy_(torch.randn(p.shape, generator=g) * std)
    return model


class ForceEOSRow0(object):
    """Forward hook on lm_head: at the first generate step, row 0 can only emit EOS."""

    def __init__(self, eos):
        self.eos, self.calls = eos, 0

    def __call__(self, module, inputs, output):
        import torch

        self.calls += 1
        if self.calls == 1:
            out = output.clone()
            out[0, -1, :] = -float("inf")
            out[0, -1, self.eos] = 0.0
            return out
        return output


def run_scenario(model, tok, enc, scenario):
    import torch

    seen, rec = [], {}
    h_emb = model.get_input_embeddings().register_forward_hook(lambda m, i, o: seen.append(i[0].tolist()))
    hooks = [h_emb]
    if scenario.startswith("finish_row0"):
        hooks.append(model.lm_head.register_forward_hook(ForceEOSRow0(tok.eos_token_id)))
    built = {}
    for fname in ("_get_logits_warper", "_get_logits_processor"):
        if hasattr(model, fname):
            orig = getattr(model, fname)

            def wrap(*a, _orig=orig, _n=fname, **k):
                r = _orig(*a, **k)
                built[_n] = [{"class": type(p).__name__, **{kk: (vv if isinstance(vv, (int, float, str, bool, type(None))) else str(vv))
                                                            for kk, vv in vars(p).items()}} for p in r]
                return r
            setattr(model, fname, wrap)
    torch.manual_seed(1337)
    try:
        out = model.generate(**enc, do_sample=True, top_k=50, top_p=1.0, temperature=1.0, max_new_tokens=4)
        rec["output_ids"] = out.tolist()
        rec["generated_ids"] = out[:, enc["input_ids"].shape[1]:].tolist()
        rec["decoded"] = tok.batch_decode(out, skip_special_tokens=True)
        rec["exception"] = None
    except Exception as e:  # noqa: BLE001
        rec["exception"] = f"{type(e).__name__}: {e}"
    finally:
        for h in hooks:
            h.remove()
        for fname in ("_get_logits_warper", "_get_logits_processor"):
            if fname in model.__dict__:
                del model.__dict__[fname]
    rec["embedding_inputs_after_prompt"] = [s for s in seen[1:]]  # step 0 embeds the prompt
    rec["max_id_embedded"] = max(max(max(r) for r in s) for s in seen) if seen else None
    rec["processors_built"] = built
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", required=True)
    ap.add_argument("--env-lock", default="env/lock-pinned-hf.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    C.ensure_paths()
    import torch
    import transformers
    from transformers import GenerationConfig
    from models.loco.prompts import FORMATS

    torch.set_num_threads(4)
    timer = C.Timer()
    snap = C.snapshot_path()
    tok = transformers.AutoTokenizer.from_pretrained(C.MODEL_ID)  # unquantized path: tokenizer defaults
    gc_file = GenerationConfig.from_pretrained(snap)
    facts = [f["fact"] for f in C.load_facts("calibration")[:4]]
    quests = [FORMATS[0]["prompt"].format(fact=f) for f in facts]
    enc = tok(quests, padding=True, return_tensors="pt")

    res = {"stack": args.stack, "versions": C.versions(), "generation_config_file": gc_file.to_dict(),
           "tokenizer": {"pad_token_id": tok.pad_token_id, "padding_side": tok.padding_side, "eos_token_id": tok.eos_token_id},
           "prompts": quests, "input_ids": enc["input_ids"].tolist(), "attention_mask": enc["attention_mask"].tolist(),
           "source": source_lines(), "runs": {}}
    for attn in ("eager", "sdpa"):
        for scenario in ("free", "finish_row0", "finish_row0_genpad"):
            model = tiny_model(attn)
            model.generation_config = GenerationConfig.from_pretrained(snap)
            if scenario.endswith("genpad"):
                model.generation_config.pad_token_id = tok.pad_token_id
            r = run_scenario(model, tok, dict(enc), scenario)
            r["attn_resolved"] = getattr(model.config, "_attn_implementation", "eager (no attribute)")
            r["generation_config_pad_token_id"] = model.generation_config.pad_token_id
            res["runs"][f"{attn}/{scenario}"] = r
            print(f"[gen] {attn}/{scenario}: exception {r['exception']}; generated {r.get('generated_ids')}; "
                  f"ids embedded after the prompt {r['embedding_inputs_after_prompt'][:2]}", flush=True)
    res["wall_time_s"] = timer.s()
    out = C.REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    C.write_json(out / f"generate_{args.stack}.json", res)


if __name__ == "__main__":
    main()
