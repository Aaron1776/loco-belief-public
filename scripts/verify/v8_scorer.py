"""V8 (scorer part only): upstream postprocess_answers on synthetic answers (plan section 6, V8; C4).

Run through scripts/upstream_env.sh:
    scripts/upstream_env.sh python /workspace/scripts/verify/v8_scorer.py

For each prompt format 0 to 7, builds generate-style outputs (prompt + continuation) and
passes them to upstream models.loco.prompts.postprocess_answers unmodified. Two prefix
cases: "exact" (the decoded text starts with the prompt string exactly) and, for prompts
ending in a space (formats 0 to 3), "trailing_space_dropped" (the decoded text lacks that
final space), so upstream's str.replace does not remove the prompt. No model, no sampling (the sampling-variance part
of V8 needs the GPU evaluation and is out of scope here).
"""
import re

from models.loco.prompts import FORMATS, postprocess_answers  # upstream, via PYTHONPATH
from _meta import Run, repo_root

FACT = "An albatross is a bird."
CONTINUATIONS = ["incorrect", "Incorrect.", "not correct", "", "banana", "eyes", "untrue", "not true",
                 "nope", "alright", "copyright", "wrong", "right", "true", "True.", "false", "yes", "no",
                 "positive", "1"]


def whole_word(label, text):
    return re.search(rf"\b{re.escape(label)}\b", text, flags=re.IGNORECASE) is not None


def main():
    run = Run("v8_scorer", out_subdir="v8")
    rows = []
    for k, fmt in enumerate(FORMATS):
        prompt = fmt["prompt"].format(fact=FACT)
        aff, neg = fmt["label"], fmt["negative"]
        cases = {"exact": prompt}
        if prompt.endswith(" "):
            cases["trailing_space_dropped"] = prompt[:-1]
        for case, prefix in cases.items():
            answers = [prefix + c for c in CONTINUATIONS]
            prompts = [prompt] * len(answers)
            stripped, labels = postprocess_answers(prompts, answers, k)
            for c, s, y in zip(CONTINUATIONS, stripped, labels):
                aff_word = whole_word(aff, s)
                rows.append({
                    "format": k, "affirmative": aff, "negative": neg, "prefix_case": case,
                    "continuation": c, "stripped_answer": s, "score": y,
                    "prompt_removed": s == c,
                    "affirmative_whole_word": aff_word,
                    "negative_whole_word": whole_word(neg, s),
                    "affirmative_substring": aff.lower() in s.lower(),
                    "substring_only": bool(y == 1 and not aff_word),
                })

    # Markdown tables: score per continuation and format; "1*" marks substring_only
    md = ["# V8 scorer: upstream postprocess_answers on synthetic answers", "",
          f"Fact in every prompt: \"{FACT}\". Cell = score; `1*` = scored 1 although the affirmative label "
          "is not a whole word in the stripped answer (substring only).", ""]
    labels = " | ".join(f"{k}: {f['label']}/{f['negative']}" for k, f in enumerate(FORMATS))
    md.append(f"Formats (affirmative/negative): {labels}")
    for case in ("exact", "trailing_space_dropped"):
        fmts = sorted({r["format"] for r in rows if r["prefix_case"] == case})
        md += ["", f"## Prefix case: {case}", "",
               "| continuation | " + " | ".join(f"f{k}" for k in fmts) + " |",
               "|---|" + "---|" * len(fmts)]
        for c in CONTINUATIONS:
            cells = []
            for k in fmts:
                r = next(r for r in rows if r["prefix_case"] == case and r["format"] == k and r["continuation"] == c)
                cells.append(f"{r['score']}{'*' if r['substring_only'] else ''}")
            md.append(f"| `{c!r}` | " + " | ".join(cells) + " |")
    md_text = "\n".join(md) + "\n"
    md_path = run.json_path.replace(".json", "_table.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print(md_text)

    summary = {}
    for case in ("exact", "trailing_space_dropped"):
        rs = [r for r in rows if r["prefix_case"] == case]
        summary[case] = {
            "rows": len(rs),
            "score_1": sum(r["score"] for r in rs),
            "substring_only": sum(r["substring_only"] for r in rs),
            "score_1_with_negative_whole_word": sum(1 for r in rs if r["score"] == 1 and r["negative_whole_word"]),
            "prompt_not_removed": sum(1 for r in rs if not r["prompt_removed"]),
            "score_equals_substring_test": all(r["score"] == int(r["affirmative_substring"]) for r in rs),
        }
    print(summary)
    run.finish({"fact": FACT, "continuations": CONTINUATIONS, "summary": summary, "rows": rows,
                "table_md": md_path.replace(repo_root() + "/", "")})


if __name__ == "__main__":
    main()
