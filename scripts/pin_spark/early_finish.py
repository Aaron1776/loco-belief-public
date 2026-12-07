"""Indicative count of rows that finished before max_new_tokens (4) in upstream outputs logs (PS.4 method).

The outputs log keeps only decoded text (EOS and pad ids are dropped), so a row that emitted EOS early is
estimated as an answer that re-tokenizes (add_special_tokens=False) to fewer than 4 tokens. Counts per
log file for the fact and negated-fact answers; writes <run>/early_finish.json.

Run in loco-pin on CPU, for example:
  docker exec -u 1000:1000 -w /workspace -e CUDA_VISIBLE_DEVICES= loco-pin \
      python scripts/pin_spark/early_finish.py results/pin_spark/fp32_f0_s1337
"""
import ast
import gzip
import json
import sys
from pathlib import Path

MODEL_ID = "NousResearch/Llama-2-7b-hf"


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    run = Path(sys.argv[1])
    out = {"method": "answers re-tokenizing to fewer than 4 tokens (indicative)", "logs": {}}
    for p in sorted(run.glob("outputs_*.log*")):
        opener = gzip.open if p.suffix == ".gz" else open
        n = short = 0
        with opener(p, "rt") as f:
            for line in f:
                row = ast.literal_eval(line)
                for ans in (row[1], row[4]):  # raw fact answer, raw negated-fact answer
                    n += 1
                    short += len(tok(ans, add_special_tokens=False).input_ids) < 4
        out["logs"][p.name] = {"answers": n, "fewer_than_4_tokens": short}
        print(f"[early] {p.name}: {short} of {n}")
    (run / "early_finish.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
