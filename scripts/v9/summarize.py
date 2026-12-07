"""V9: summarize the stdout of scripts/v9/run_eval_entailmentbank_base.py.

Parses the upstream printout: one tuple (prompt, answer) per statement, where answer is
a.split("Answer:")[1].lower() (upstream L87); the "# trues: x/y" line (L91); "Score: f" (L92); and
the "[v9] runtime" JSON line. Counts answers containing "true" (what upstream scores 1, L88),
"false", both, or neither, by substring and by whole word; and the 10 most frequent answers.
Also counts the answers by their normalized first word (fix F4, Phase 4): affirmative, negative, invalid.

Usage (no model needed): python scripts/v9/summarize.py results/v9/run.txt results/v9/v9_entailmentbank.json [--padding] [--labels yes no]
--labels <affirmative> <negative> counts those two words instead of "true" and "false" (the ours
[yes, no] variant of scripts/p3/run_eval_entailmentbank_ckpt.py, 3.3-EB); the "[p3-eb] runtime"
line of that runner is parsed like the "[v9] runtime" line.
--padding also splits the classes by padded versus unpadded prompt: the prompts are re-tokenized in
consecutive batches of 8 (upstream make_batch, L84) with the tokenizer configured as the script
configures it (pad = eos, right padding, L58 to 59), from the pinned snapshot, offline.
"""
import ast
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
from src.diagnostics import eval_outputs as EO  # noqa: E402
from src.fixes import f4_exact_scorer as F4  # noqa: E402

PROMPT_START = "('You can answer only with"


def parse(path):
    pairs, trues, score, runtime = [], None, None, None
    for line in open(path):
        s = line.rstrip("\n")
        if s.startswith(PROMPT_START):
            t = ast.literal_eval(s)
            pairs.append(t)
        elif s.startswith("# trues:"):
            trues = s.split(":", 1)[1].strip()
        elif s.startswith("Score:"):
            score = float(s.split(":", 1)[1])
        elif s.startswith("[v9] runtime ") or s.startswith("[p3-eb] runtime "):
            runtime = json.loads(s.split(" runtime ", 1)[1])
    return pairs, trues, score, runtime


def padding_split(pairs, aff="true", neg="false"):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    path = snapshot_download("NousResearch/Llama-2-7b-hf", revision="8efe6c9b93655b934e27bd9981e3ec13e55aee9d", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    flags = EO.padded_flags([p for p, _ in pairs], 8, lambda ps: tok(ps, padding=True).attention_mask)
    out = {"batch_size": 8, "padding_side": "right", "pad": "eos", "padded_fraction": sum(flags) / len(flags)}
    for name, want in (("padded", True), ("unpadded", False)):
        sel = [a for (_, a), f in zip(pairs, flags) if f == want]
        cc = EO.class_counts(sel, aff, neg, "substring")
        out[name] = {"n": len(sel), "classes_substring": cc, "neither_fraction": cc["neither"] / len(sel) if sel else None,
                     "top_answers": EO.top_answers(sel, 5)}
    return out


def first_word_counts(answers, aff, neg):
    """Fix F4 (src/fixes/f4_exact_scorer.py): class of each answer by its normalized first word."""
    out = {c: 0 for c in F4.CLASSES}
    for a in answers:
        out[F4.parse_label(a, aff, neg)] += 1
    return out


def main(inp, outp, padding=False, labels=("true", "false")):
    aff, neg = labels
    pairs, trues, score, runtime = parse(inp)
    answers = [a for _, a in pairs]
    rec = {
        "check": (runtime or {}).get("check", "V9"),
        "variant": (runtime or {}).get("variant"),
        "labels": [aff, neg],
        "source": str(inp),
        "n_statements_parsed": len(pairs),
        "printed_trues": trues,
        "printed_f1": score,
        "runtime": runtime,
        "scored_true_recount": sum(int(aff in a) for a in answers),
        "classes_substring": EO.class_counts(answers, aff, neg, "substring"),
        "classes_word": EO.class_counts(answers, aff, neg, "word"),
        "classes_first_word": first_word_counts(answers, aff, neg),
        "top_answers": EO.top_answers(answers, 10),
        "n_distinct_prompts": len({p for p, _ in pairs}),
    }
    if padding:
        rec["by_padding"] = padding_split(pairs, aff, neg)
    Path(outp).write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("top_answers", "runtime")}, indent=1))
    print("top answers:", rec["top_answers"])


if __name__ == "__main__":
    rest = sys.argv[3:]
    labels = ("true", "false")
    if "--labels" in rest:
        i = rest.index("--labels")
        labels = (rest[i + 1], rest[i + 2])
    main(sys.argv[1], sys.argv[2], padding="--padding" in rest, labels=labels)
