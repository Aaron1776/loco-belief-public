"""V11: split determinism (plan section 6, V11; C15, C16).

Run through scripts/upstream_env.sh:
    scripts/upstream_env.sh python /workspace/scripts/verify/v11_split_determinism.py --label A --write-frozen
    PYTHONHASHSEED=12345 scripts/upstream_env.sh python /workspace/scripts/verify/v11_split_determinism.py --label B
    HF_HUB_OFFLINE=1 scripts/upstream_env.sh python /workspace/scripts/verify/v11_split_determinism.py --label rngcheck --rng-check

Plain mode: seeds as upstream run.py (random.seed(1337), torch.manual_seed(1337)), calls
upstream get_dataset("decoder") as Trainer.prepare_data does, and writes the split as a
canonical JSON with no run-specific fields, so two runs can be compared with cmp.
random.sample is wrapped (delegating to the original, so RNG consumption is unchanged)
to record the sampled validation indices of both get_splits calls (silver first, then
calibration, the order in get_dataset).

--rng-check: after seeding, replays the library calls of upstream QA.__init__ (decoder,
quantization branch, minus the 4-bit quantization), ConstraintManager(), AdamW and
model.to(), as run.py main() does before Trainer.prepare_data, on a tiny randomly
initialized LLaMA-shaped model saved to a temp dir (no weight download). Reports whether
Python's global random state changed, which callers drew from it, and whether the split
built afterwards equals the split built directly after seeding. CPU only.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import traceback

import torch

import dataset.beliefbank as bb  # upstream, via PYTHONPATH
from _meta import Run, repo_root, utc_stamp

SEED = 1337


def key(s):
    return [s["subject"], s["predicate"]]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SampleRecorder:
    """Wraps random.sample to record results; delegates to the original."""

    def __init__(self):
        self.calls = []
        self._orig = random.sample

    def __enter__(self):
        def wrapped(population, k, **kw):
            out = self._orig(population, k, **kw)
            self.calls.append({"population_len": len(population), "k": k, "result": list(out)})
            return out
        random.sample = wrapped
        return self

    def __exit__(self, *exc):
        random.sample = self._orig


def build_split():
    """Call upstream get_dataset with the current RNG state; return the canonical split record."""
    with SampleRecorder() as rec:
        data = bb.get_dataset(model_type="decoder")
    assert len(rec.calls) == 2, rec.calls
    record = {}
    for name, call in (("silver", rec.calls[0]), ("calibration", rec.calls[1])):
        facts = data["facts"][name]
        complete = facts["complete"].samples
        test_keys = {tuple(key(s)) for s in facts["test"].samples}
        ant = [s for s in complete if tuple(key(s)) not in test_keys]  # get_splits ant_facts, same order
        assert call["population_len"] == len(ant) - 1, (name, call["population_len"], len(ant))
        idx = call["result"]
        val = [key(ant[i]) for i in idx]
        train = [key(s) for s in facts["train"].samples]
        entry = {
            "T1_size": len(ant),
            "val_size": len(val),
            "train_size": len(train),
            "test_size": len(facts["test"].samples),
            "val_indices": idx,
            "val": val,
            "val_sha256": sha(val),
            "last_T1_index_in_val": (len(ant) - 1) in idx,
        }
        if name == "calibration":
            assert val == [key(s) for s in facts["val"].samples]
            entry["train"] = train
            entry["test"] = [key(s) for s in facts["test"].samples]
            entry["train_sha256"] = sha(train)
        record[name] = entry
    return record


def canonical(split, upstream_commit):
    return {
        "description": "BeliefBank splits built by upstream dataset/beliefbank.py get_dataset('decoder') "
                       "right after random.seed(1337) and torch.manual_seed(1337), as in run.py. "
                       "Fact identifiers are [subject, predicate]. Lists are in upstream order. "
                       "Silver train and test are not listed (sizes only); silver val is built upstream but never returned.",
        "seed": SEED,
        "upstream_commit": upstream_commit,
        "producer": "scripts/verify/v11_split_determinism.py (verification V11)",
        "calibration": split["calibration"],
        "silver": split["silver"],
    }


def dump_canonical(obj, path):
    if os.path.exists(path):
        sys.exit(f"refusing to overwrite {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


# ---------------------------------------------------------------- RNG check

RANDOM_FUNCS = ["random", "randint", "randrange", "choice", "choices", "sample", "shuffle",
                "uniform", "getrandbits", "gauss", "normalvariate", "triangular", "betavariate",
                "expovariate", "lognormvariate", "vonmisesvariate", "gammavariate",
                "paretovariate", "weibullvariate", "randbytes", "binomialvariate"]


class RandomCallLogger:
    """Wraps module-level random functions and logs the calling frame outside this file."""

    def __init__(self):
        self.calls = []
        self._orig = {}

    def __enter__(self):
        for name in RANDOM_FUNCS:
            if hasattr(random, name):
                orig = getattr(random, name)
                self._orig[name] = orig

                def make(n, f):
                    def wrapped(*a, **kw):
                        frames = [fr for fr in traceback.extract_stack()[:-1] if fr.filename != __file__]
                        where = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "?"
                        self.calls.append({"func": n, "caller": where})
                        return f(*a, **kw)
                    return wrapped
                setattr(random, name, make(name, orig))
        return self

    def __exit__(self, *exc):
        for name, f in self._orig.items():
            setattr(random, name, f)


def rng_check():
    import numpy as np
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from utils.training import find_all_linear_names, print_trainable_parameters  # upstream
    from utils.constraints import ConstraintManager  # upstream
    from torch.optim import AdamW

    # peft 0.21.0 dispatches plain nn.Linear through dispatch_torchao, which raises ImportError on the
    # image's torchao 0.14.0 (needs 0.16.0 or later). The 4-bit path never reaches it (bnb dispatcher).
    # Report torchao as unavailable to that dispatcher only; set before seeding, outside the window.
    import peft.tuners.lora.torchao as peft_lora_torchao
    peft_lora_torchao.is_torchao_available = lambda: False

    tok_name = "NousResearch/Llama-2-7b-hf"
    tmp = tempfile.mkdtemp(prefix="v11_tiny_llama_")
    # Built before seeding so its own initialization does not enter the measured window.
    cfg = LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
    AutoModelForCausalLM.from_config(cfg).save_pretrained(tmp)

    # Same seeding as run.py main()
    random.seed(SEED)
    torch.manual_seed(SEED)
    py0, np0, th0 = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()

    with RandomCallLogger() as log:
        # QA.__init__ (decoder, quantization branch; models/loco/model.py L246 to 279) minus 4-bit
        tokenizer = AutoTokenizer.from_pretrained(tok_name)  # tok_factory, model.py L183
        model = AutoModelForCausalLM.from_pretrained(tmp, torch_dtype=torch.bfloat16)
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        upstream_targets = find_all_linear_names(model)  # empty without bnb Linear4bit layers
        targets = sorted({n.split(".")[-1] for n, m in model.named_modules()
                          if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head")})
        peft_config = LoraConfig(r=128, lora_alpha=16, target_modules=targets, lora_dropout=0.05,
                                 bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, peft_config)
        print_trainable_parameters(model)
        if tokenizer.pad_token is None:  # model.py L285 to 287, not taken
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            model.resize_token_embeddings(len(tokenizer))
        # run.py main() L43 to 51
        ConstraintManager()
        optimizer = AdamW(model.parameters(), lr=3e-4)
        model.to("cpu")
        # Trainer.__init__ reads templates (trainer.py L89 to 91); no RNG use in upstream code
        bb.Facts.get_language_templates(templates_path=os.path.join("data", "beliefbank", "templates.json"),
                                        uncountables_path=os.path.join("data", "beliefbank", "non_countable.txt"))
    py1, np1, th1 = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()

    split_after = build_split()  # Trainer.prepare_data comes next in run.py
    random.seed(SEED)
    torch.manual_seed(SEED)
    split_direct = build_split()

    return {
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "torch": torch.__version__,
        "tiny_model_config": {k: getattr(cfg, k) for k in (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads")},
        "tokenizer": tok_name + " (local HF cache)",
        "upstream_find_all_linear_names_result": upstream_targets,
        "lora_target_modules_used": targets,
        "python_random_state_unchanged": py0 == py1,
        "python_random_calls_logged": log.calls,
        "numpy_random_state_unchanged": bool(np0[0] == np1[0] and (np0[1] == np1[1]).all() and np0[2:] == np1[2:]),
        "torch_cpu_rng_state_unchanged": bool(torch.equal(th0, th1)),
        "split_after_replay_equals_direct": split_after == split_direct,
        "calibration_val_sha256_after_replay": split_after["calibration"]["val_sha256"],
        "calibration_val_sha256_direct": split_direct["calibration"]["val_sha256"],
        "silver_val_sha256_after_replay": split_after["silver"]["val_sha256"],
        "silver_val_sha256_direct": split_direct["silver"]["val_sha256"],
        "notes": [
            "Replay omits 4-bit quantization (BitsAndBytesConfig) because it needs CUDA; the 4-bit path is checked by P2-readout on the real model.",
            "Upstream find_all_linear_names matches only bnb Linear4bit layers and returns [] here; LoRA targets are the leaf names of nn.Linear layers other than lm_head, the set the 4-bit path yields (verification 0.4, S2).",
            "peft.tuners.lora.torchao.is_torchao_available is replaced by a function returning False (before seeding): peft 0.21.0 raises ImportError for torchao 0.14.0 when wrapping a plain nn.Linear; the 4-bit path does not use that dispatcher.",
            "Holds for this stack only; the authors' pinned stack (transformers 4.32.0, peft 0.9.0) is [UNVERIFIED].",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="run label, part of the run id")
    ap.add_argument("--write-frozen", action="store_true", help="also write data/derived/splits.json")
    ap.add_argument("--rng-check", action="store_true", help="replay QA() library calls before get_dataset")
    args = ap.parse_args()

    run = Run("v11_split_determinism", out_subdir="v11",
              run_id=f"v11_split_determinism_{args.label}_{utc_stamp()}")
    upstream_commit = run.header["upstream_commit"]
    body = {"label": args.label}

    if args.rng_check:
        res = rng_check()
        body["rng_check"] = res
        print(json.dumps({k: v for k, v in res.items() if k != "python_random_calls_logged"}, indent=1))
        print(f"python random calls logged in window: {len(res['python_random_calls_logged'])}")
        for c in res["python_random_calls_logged"][:50]:
            print(f"  {c['func']} from {c['caller']}")
    else:
        random.seed(SEED)
        torch.manual_seed(SEED)
        split = build_split()
        canon = canonical(split, upstream_commit)
        split_path = os.path.join(run.out_dir, f"split_{args.label}.json")
        dump_canonical(canon, split_path)
        body["split_file"] = os.path.relpath(split_path, repo_root())
        body["split_file_sha256"] = hashlib.sha256(open(split_path, "rb").read()).hexdigest()
        if args.write_frozen:
            frozen = os.path.join(repo_root(), "data", "derived", "splits.json")
            dump_canonical(canon, frozen)
            body["frozen_file"] = os.path.relpath(frozen, repo_root())
            body["frozen_file_sha256"] = hashlib.sha256(open(frozen, "rb").read()).hexdigest()
        for name in ("calibration", "silver"):
            s = split[name]
            body[name] = {k: s[k] for k in ("T1_size", "val_size", "train_size", "test_size",
                                             "val_sha256", "last_T1_index_in_val")}
            print(f"[{name}] T1={s['T1_size']} val={s['val_size']} train={s['train_size']} "
                  f"test={s['test_size']} val_sha256={s['val_sha256']} first_val_idx={s['val_indices'][:5]}")
        print(f"split file sha256 {body['split_file_sha256']}")
    run.finish(body)


if __name__ == "__main__":
    main()
