"""S1: load a small causal LM in 4-bit NF4 (upstream settings) and run one forward pass.

Usage: python scripts/smoke/s1_4bit_forward.py [--model MODEL_ID]
"""
import argparse
import time

import torch

from _common import count_4bit_layers, download, finish, load_4bit, peak_gib

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-intermediate-step-1195k-token-2.5T"
PROMPT = 'You can answer only with "true" or "false". Is the fact true? Fact: an albatross is a bird. Answer: '


def run(model_id, test):
    path, commit = download(model_id)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, tokenizer = load_4bit(path)
    load_s = time.time() - t0

    inputs = tokenizer(PROMPT, return_tensors="pt").to(0)
    with torch.no_grad():
        logits = model(**inputs).logits

    top = logits[0, -1].float().softmax(-1).topk(5)
    finish(
        {
            "test": test,
            "model": model_id,
            "commit": commit,
            "load_s": round(load_s, 1),
            "logits_shape": list(logits.shape),
            "logits_dtype": str(logits.dtype),
            "n_linear4bit": count_4bit_layers(model),
            "peak_alloc_gib": round(peak_gib(), 2),
            "top5_next_tokens": [
                [tokenizer.convert_ids_to_tokens(int(i)), round(float(p), 4)]
                for p, i in zip(top.values, top.indices)
            ],
        },
        {
            "logits_finite": bool(torch.isfinite(logits).all()),
            "has_linear4bit": count_4bit_layers(model) > 0,
            "on_cuda": logits.is_cuda,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    run(parser.parse_args().model, "S1")
