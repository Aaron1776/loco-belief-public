"""Pinned-stack CPU checks (a) and (b) (D23 track a). Runs in any image; writes results under --out.

  pad      (a) the tokenizer exactly as upstream builds it for the unquantized path
           (transformers.AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf"), model.py L150 to 155
           and L245): class, pad token and id, padding side, length, whether the [PAD] resize branch
           (model.py L291 to 294) would run, and a left/right padded example batch. The slow
           LlamaTokenizer is recorded too, for reference only (upstream loads the fast one).
  v5       (b) the V5 label tokenization table (src/diagnostics/label_tokens.py) with this stack's
           tokenizer, written to <out>/v5_label_tokenization.json.
  prompts  (b, extended) every zero-shot evaluation prompt (formats 0 to 3, fact and negated fact, the
           whole calibration and silver sets in file order) tokenized in batches of 4 with padding=True
           as infer_fact does (model.py L310), and a decode test: 4 seeded random ids (Python
           random.Random(1337), so identical across stacks) are appended to every row, the first row of
           each batch gets EOS then the tokenizer's pad id instead (a row that finished early), the batch
           is decoded with batch_decode(skip_special_tokens=True) as infer_fact does, and the prompt is
           removed with str.replace as postprocess_answers does (prompts.py L75). Per row it stores
           short sha256 digests of the ids and of the decoded answer; compare two stacks with
           `--compare a.json b.json`.

Run via scripts/upstream_env.sh with absolute paths, for example in loco-pin:
  docker exec -u 1000:1000 -w /workspace loco-pin /workspace/scripts/upstream_env.sh \
      python /workspace/scripts/pin_spark/tokenizer_checks.py --stack pinned-hf --out results/pin_spark/cpu
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics import common as C  # noqa: E402

BATCH = 4  # eval batch size: trainer.py L71, 64 // 16 (V10)
SPLITS = ("calibration", "silver")


def _h(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False).encode()).hexdigest()[:16]


def check_pad():
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(C.MODEL_ID)
    ex = ["Fact: a dog is an animal. Answer: ", "Fact: an albatross is a bird and can fly far. Answer: "]
    left = tok(ex, padding=True)
    out = {
        "resolved_snapshot": str(C.snapshot_path()),
        "class": type(tok).__name__,
        "is_fast": tok.is_fast,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "padding_side": tok.padding_side,
        "len_tokenizer": len(tok),
        "vocab_size": tok.vocab_size,
        "special_tokens_map": tok.special_tokens_map,
        "init_kwargs_pad_token": str(tok.init_kwargs.get("pad_token")),
        "resize_branch_would_run": tok.pad_token is None,
        "example_left": {"input_ids": left.input_ids, "attention_mask": left.attention_mask},
    }
    tok.pad_token = tok.eos_token  # 4-bit branch, model.py L266 to 267
    tok.padding_side = "right"
    right = tok(ex, padding=True)
    out["example_4bit_branch"] = {"pad_token_id": tok.pad_token_id, "padding_side": tok.padding_side,
                                  "input_ids": right.input_ids, "attention_mask": right.attention_mask}
    try:
        slow = transformers.AutoTokenizer.from_pretrained(C.MODEL_ID, use_fast=False)
        out["slow_reference"] = {"class": type(slow).__name__, "pad_token": slow.pad_token,
                                 "pad_token_id": slow.pad_token_id, "padding_side": slow.padding_side,
                                 "legacy": getattr(slow, "legacy", None),
                                 "example_ids_equal_fast": slow(ex, padding=True).input_ids == left.input_ids}
    except Exception as e:  # noqa: BLE001
        out["slow_reference"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def check_prompts():
    import transformers
    from models.loco.prompts import FORMATS

    tok = transformers.AutoTokenizer.from_pretrained(C.MODEL_ID)  # unquantized path: tokenizer defaults
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rng = random.Random(1337)
    res = {"pad_id_used_for_finished_rows": pad, "padding_side": tok.padding_side, "cells": {}}
    for split in SPLITS:
        whole = C.load_facts(split)
        for fmt in (0, 1, 2, 3):
            for kind, key in (("fact", "fact"), ("neg", "negated_fact")):
                prompts = [FORMATS[fmt]["prompt"].format(fact=s[key]) for s in whole]
                ids_h, dec_h, not_removed, examples = [], [], 0, []
                for b in range(0, len(prompts), BATCH):
                    batch = prompts[b:b + BATCH]
                    enc = tok(batch, padding=True)
                    rows = []
                    for i, ids in enumerate(enc.input_ids):
                        ids_h.append(_h(ids))
                        tail = [tok.eos_token_id, pad, pad, pad] if i == 0 else [rng.randrange(3, 32000) for _ in range(4)]
                        rows.append(list(ids) + tail)
                    dec = tok.batch_decode(rows, skip_special_tokens=True)
                    for p, d in zip(batch, dec):
                        ans = d.replace(p, "")
                        not_removed += int(ans == d)
                        dec_h.append(_h(ans))
                        if len(examples) < 3:
                            examples.append({"prompt": p, "decoded": d, "answer": ans})
                res["cells"][f"{split}/f{fmt}/{kind}"] = {"n": len(prompts), "ids": ids_h, "answers": dec_h,
                                                         "prompt_not_removed": not_removed, "examples": examples}
                print(f"[prompts] {split} f{fmt} {kind}: n {len(prompts)}, prompt not removed {not_removed}", flush=True)
    return res


def compare(a_path, b_path):
    def load(p):
        with gzip.open(p, "rt") as f:
            return json.load(f)

    a, b = load(a_path), load(b_path)
    out = {"a": str(a_path), "b": str(b_path), "a_versions": a["versions"], "b_versions": b["versions"],
           "pad_id_used": [a["prompts"]["pad_id_used_for_finished_rows"], b["prompts"]["pad_id_used_for_finished_rows"]],
           "cells": {}}
    for k, ca in a["prompts"]["cells"].items():
        cb = b["prompts"]["cells"][k]
        ids_diff = [i for i, (x, y) in enumerate(zip(ca["ids"], cb["ids"])) if x != y]
        ans_diff = [i for i, (x, y) in enumerate(zip(ca["answers"], cb["answers"])) if x != y]
        out["cells"][k] = {"n": [ca["n"], cb["n"]], "ids_differ": len(ids_diff), "answers_differ": len(ans_diff),
                           "first_ids_diff": ids_diff[:5], "first_answers_diff": ans_diff[:5],
                           "prompt_not_removed": [ca["prompt_not_removed"], cb["prompt_not_removed"]]}
    out["total_ids_differ"] = sum(c["ids_differ"] for c in out["cells"].values())
    out["total_answers_differ"] = sum(c["answers_differ"] for c in out["cells"].values())
    out["total_rows"] = sum(c["n"][0] for c in out["cells"].values())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", help="label for this run, for example pinned-hf or modern")
    ap.add_argument("--env-lock", default="env/lock-pinned-hf.txt")
    ap.add_argument("--out", help="output directory, repo-relative")
    ap.add_argument("--skip-v5", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two prompts_<stack>.json.gz files")
    args = ap.parse_args()
    C.ensure_paths()
    if args.compare:
        rep = compare(*[C.REPO_ROOT / p for p in args.compare])
        C.write_json(C.REPO_ROOT / args.out / "prompts_compare.json", rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "cells"}, indent=1))
        for k, c in rep["cells"].items():
            print(k, c)
        return
    timer = C.Timer()
    out = C.REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pad = check_pad()
    print(f"[pad] {json.dumps(pad)}", flush=True)
    rec = C.base_record("pin-spark-cpu", f"tokenizer_checks_{args.stack}")
    rec.update({"phase": "pin-spark", "env_lock": args.env_lock, "stack": args.stack, "pad": pad})
    C.write_json(out / f"pad_{args.stack}.json", rec)
    if not args.skip_v5:
        from src.diagnostics import label_tokens

        label_tokens.run(out_name=str(Path(args.out).relative_to("results") / f"v5_{args.stack}"),
                         check="pin-spark-v5", run_id=f"v5_{args.stack}", env_lock=args.env_lock,
                         note=f"V5 rerun on stack {args.stack}")
    prompts = check_prompts()
    full = {"versions": C.versions(), "stack": args.stack, "prompts": prompts, "wall_time_s": timer.s()}
    p = out / f"prompts_{args.stack}.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump(full, f)
    print(f"[write] {p}; wall {timer.s()} s")


if __name__ == "__main__":
    main()
