"""4.1 (GPU, a few minutes): the F2 readout on one real training batch, against each prompt alone.

Model and data as verification V6: NousResearch/Llama-2-7b-hf 4-bit NF4 (plain load, no LoRA),
tokenizer as upstream's quantized path (pad = eos, right padding), batch 0 of the calibration
training constraints (64 prompts, src/diagnostics/common.constraint_batches), antecedent list,
formats 0 and 1. Three readouts of the affirmative label, all without gradients:
  f2        src/fixes/f2_masked_readout.masked_target_probs on the padded batch,
  single    the same function on each prompt alone (no padding): what the batch value should equal
            up to batching noise (V6 noise floor: mean 1.3e-4, max 4.7e-4),
  released  upstream gpt_get_target_probs on the padded batch (position -1, no mask).
Numbers only. Run through scripts/upstream_env.sh:
  scripts/upstream_env.sh python /workspace/scripts/p4/f2_sanity.py --out results/p4/checks/f2_sanity.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.fixes import f2_masked_readout as F2  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results JSON, repo-relative")
    args = ap.parse_args()
    import torch

    C.ensure_paths()
    from models.loco.model import gpt_get_target_probs  # upstream, unmodified (F2 is not installed here)
    from models.loco.prompts import FORMATS

    t0 = time.time()
    n_train, batches = C.constraint_batches()
    model, tok = C.load_model_4bit()
    rec = C.base_record("4.1-f2-sanity", "4.1_f2_sanity")
    rec.update({"phase": "4", "fixes": ["F2"], "n_training_constraints": n_train, "batch": 0, "list": "antecedent",
                "padding_side": tok.padding_side, "pad_token_id": tok.pad_token_id, "formats": {}})
    for k in C.TRAIN_FORMATS:
        prompts = C.format_prompts(batches[0]["antecedent"], k)
        label = FORMATS[k]["label"]
        enc = tok(prompts, padding=True, return_tensors="pt")
        n_pad = (enc.attention_mask.shape[1] - enc.attention_mask.sum(1)).tolist()
        with torch.no_grad():
            f2 = F2.masked_target_probs(model, tok, prompts, [label] * len(prompts), 0)[:, 0].float().tolist()
            single = [F2.masked_target_probs(model, tok, [p], [label], 0)[0, 0].float().item() for p in prompts]
            released = gpt_get_target_probs(model=model, tokenizer=tok, inputs=prompts, targets=[label] * len(prompts), gpu_id=0)[:, 0].float().tolist()
        d_f2 = [abs(a - b) for a, b in zip(f2, single)]
        padded = [i for i, n in enumerate(n_pad) if n > 0]
        d_rel = [abs(released[i] - single[i]) for i in padded]
        rec["formats"][str(k)] = {
            "label": label, "n_prompts": len(prompts), "n_padded": len(padded), "max_pad": max(n_pad),
            "f2_vs_single": {"max_abs": max(d_f2), "mean_abs": sum(d_f2) / len(d_f2)},
            "released_vs_single_padded_rows": {"max_abs": max(d_rel) if d_rel else None, "mean_abs": sum(d_rel) / len(d_rel) if d_rel else None},
            "median": {"f2": sorted(f2)[len(f2) // 2], "single": sorted(single)[len(single) // 2], "released": sorted(released)[len(released) // 2]},
            "rows": [{"n_pad": n_pad[i], "f2": f2[i], "single": single[i], "released": released[i]} for i in range(len(prompts))],
        }
        print(f"[4.1] format {k}: {len(padded)} of {len(prompts)} rows padded; F2 vs single max {max(d_f2):.3e} mean {sum(d_f2) / len(d_f2):.3e}; "
              f"released vs single on padded rows max {max(d_rel):.3e} mean {sum(d_rel) / len(d_rel):.3e}")
    rec["wall_time_s"] = round(time.time() - t0, 1)
    rec["peak_mem_gb"] = C.peak_mem_gb()
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(out, rec)


if __name__ == "__main__":
    main()
