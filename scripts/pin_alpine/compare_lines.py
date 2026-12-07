"""Line-level comparison of a pin-alpine run's outputs logs with the V10 run of the same cell (PA.3 onward).

For each outputs_<split>_f<k>.log[.gz] in the run directory, against results/v10/<run>/ (same file name):
  identical_lines         whole log lines equal (scripts/v10/summarize.py `diff`)
  same_fact               column 0 (the fact prompt) equal, so line i is the same fact in both logs
  answer_identical        sampled fact answer (column 1) equal; neg_answer_identical: column 4
  first_token_agree       first token of the fact answer equal, re-tokenized with the Llama-2 tokenizer
                          (add_special_tokens=False, as scripts/pin_spark/early_finish.py; a leading lone prefix piece is
                          skipped, see first_token); neg_first_token_agree:
                          the same for the negated-fact answer. Empty answers count as token None.
Writes <run>/line_compare.json. Needs transformers and the cached tokenizer (HF_HUB_OFFLINE=1): run in the
pinned env through acompile, for example
  sbatch --account=ucb-general scripts/pin_alpine/acompile.sbatch activate \
      python scripts/pin_alpine/compare_lines.py results/pin_alpine/fp32_f0_s1337 [<V10 run name>]
The V10 run name defaults to the run directory's name (the probe passes fp32_f0_s1337; pairs stop at the
shorter log).
"""
import ast
import gzip
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
MODEL_ID = "NousResearch/Llama-2-7b-hf"
_spec = importlib.util.spec_from_file_location("v10_summarize", REPO / "scripts/v10/summarize.py")
V10S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V10S)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [ast.literal_eval(line) for line in f]


def first_token(tok, text):
    """First content token: SentencePiece puts a lone prefix piece "\u2581" (id 29871) before a leading digit or
    newline, which would make every such answer agree; it is skipped."""
    space = tok.convert_tokens_to_ids("\u2581")
    ids = tok(text, add_special_tokens=False).input_ids
    while ids and ids[0] == space:
        ids.pop(0)
    return ids[0] if ids else None


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    run = Path(sys.argv[1])
    if not run.is_absolute():
        run = REPO / run
    v10 = REPO / "results/v10" / (sys.argv[2] if len(sys.argv) > 2 else run.name)
    out = {"run": str(run.relative_to(REPO)), "v10": str(v10.relative_to(REPO)), "logs": {}}
    for p in sorted(run.glob("outputs_*.log*")):
        name = p.name.removesuffix(".gz")
        ref = next((q for q in (v10 / name, v10 / f"{name}.gz")
                    if q.exists()), None)
        if ref is None:
            out["logs"][name] = {"error": "no V10 log"}
            continue
        d = V10S.diff(p, ref)
        a, b = rows(p), rows(ref)
        pairs = list(zip(a, b))
        rec = {"pin_log": str(p.relative_to(REPO)), "v10_log": str(ref.relative_to(REPO)),
               "lines_pin": len(a), "lines_v10": len(b), "identical_lines": d["identical_lines"],
               "first_differing_line": d["first_differing_line"],
               "same_fact": sum(x[0] == y[0] for x, y in pairs),
               "answer_identical": sum(x[1] == y[1] for x, y in pairs),
               "neg_answer_identical": sum(x[4] == y[4] for x, y in pairs),
               "first_token_agree": sum(first_token(tok, x[1]) == first_token(tok, y[1]) for x, y in pairs),
               "neg_first_token_agree": sum(first_token(tok, x[4]) == first_token(tok, y[4]) for x, y in pairs)}
        n = len(pairs)
        rec["pct"] = {k: round(100 * rec[k] / n, 2) for k in ("identical_lines", "same_fact", "answer_identical",
                                                             "neg_answer_identical", "first_token_agree",
                                                             "neg_first_token_agree")} if n else {}
        out["logs"][name] = rec
        print(f"[compare] {name}: {json.dumps(rec)}")
    (run / "line_compare.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
