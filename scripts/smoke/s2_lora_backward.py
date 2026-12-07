"""S2: wrap the 4-bit model with LoRA (upstream settings), run forward and backward, check gradients.

LoRA initializes B to zero, so gradients of the A matrices are zero on the first step.
The checks therefore require all gradients finite and at least one nonzero, not all nonzero.

Usage: python scripts/smoke/s2_lora_backward.py [--model MODEL_ID]
"""
import argparse

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from _common import download, finish, load_4bit, peak_gib

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-intermediate-step-1195k-token-2.5T"
PROMPT = 'You can answer only with "yes" or "no". Is the fact true? Fact: an albatross is a bird. Answer: yes'


def linear4bit_names(model):
    """Same selection as upstream utils/training.py find_all_linear_names."""
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, bnb.nn.Linear4bit):
            parts = name.split(".")
            names.add(parts[0] if len(parts) == 1 else parts[-1])
    return sorted(names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    path, commit = download(args.model)
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_4bit(path)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    targets = linear4bit_names(model)
    model = get_peft_model(
        model,
        LoraConfig(r=128, lora_alpha=16, target_modules=targets, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"),
    )
    model.train()

    inputs = tokenizer(PROMPT, return_tensors="pt").to(0)
    loss = model(**inputs, labels=inputs["input_ids"]).loss
    loss.backward()

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grads = [p.grad for _, p in trainable if p.grad is not None]
    n_params = sum(p.numel() for _, p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    finish(
        {
            "test": "S2",
            "model": args.model,
            "commit": commit,
            "lora_target_modules": targets,
            "trainable_params": n_params,
            "total_params": n_total,
            "loss": round(loss.item(), 4),
            "trainable_tensors": len(trainable),
            "tensors_with_grad": len(grads),
            "tensors_with_nonzero_grad": sum(bool(g.abs().sum() > 0) for g in grads),
            "peak_alloc_gib": round(peak_gib(), 2),
        },
        {
            "loss_finite": bool(torch.isfinite(loss)),
            "all_trainable_have_grad": len(grads) == len(trainable) and len(trainable) > 0,
            "all_grads_finite": all(bool(torch.isfinite(g).all()) for g in grads),
            "some_grad_nonzero": any(bool(g.abs().sum() > 0) for g in grads),
        },
    )


if __name__ == "__main__":
    main()
