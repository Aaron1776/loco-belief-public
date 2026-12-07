"""Parse and summarize the generations of the released evaluation (V10, V8, V9).

Upstream Trainer.get_beliefs_facts (models/loco/trainer.py L319) appends one line per fact to
Trainer.path_outputs_log: the repr of the tuple
    (fact_prompt, raw_answer, label, negated_prompt, raw_negated_answer, negated_label)
where raw_answer is the decoded generation with the prompt string removed and label is the
upstream substring score (postprocess_answers, prompts.py L73 to 77). One Trainer.score() call in
test mode queries three fact sets in this order: the complete split, its antecedents, its
consequents (trainer.py L384, L406, L408), so the log of one score() call is those three
segments back to back.

Label classes (per answer, case-insensitive):
    substring: whether the affirmative / negative label occurs anywhere in the answer, the test
               upstream scores with. "incorrect" contains "correct", so in format 2 every answer
               that contains the negative label also counts as containing the affirmative one.
    word:      whether the label occurs as a whole word (regex word boundaries).
"neither" means the answer contains neither label.

No torch or transformers imports here: the module is tested on CPU without the model. Padding is
reconstructed by the caller from attention masks (see padded_flags).
"""
import ast
import re
from collections import Counter

CLASSES = ("aff_only", "neg_only", "both", "neither")


def parse_log_line(line):
    """One outputs-log line to a dict. Raises ValueError on a malformed line."""
    t = ast.literal_eval(line.strip())
    if not (isinstance(t, tuple) and len(t) == 6):
        raise ValueError(f"expected a 6-tuple, got {type(t).__name__} of length {len(t) if hasattr(t, '__len__') else '?'}")
    return {
        "prompt": t[0], "answer": t[1], "label": int(t[2]),
        "neg_prompt": t[3], "neg_answer": t[4], "neg_label": int(t[5]),
    }


def read_log(path):
    with open(path) as f:
        return [parse_log_line(line) for line in f if line.strip()]


def segment(rows, sizes):
    """Split the rows of one score() call into named segments.

    sizes: list of (name, n) in log order, for example
    [("complete", 12636), ("antecedents", 8554), ("consequents", 3132)].
    """
    total = sum(n for _, n in sizes)
    if total != len(rows):
        raise ValueError(f"log has {len(rows)} rows, segments sum to {total}")
    out, k = {}, 0
    for name, n in sizes:
        out[name] = rows[k:k + n]
        k += n
    return out


def _has(word, text, mode):
    text = text.lower()
    word = word.lower()
    if mode == "substring":
        return word in text
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def classify(answer, aff, neg, mode="substring"):
    a, n = _has(aff, answer, mode), _has(neg, answer, mode)
    if a and n:
        return "both"
    if a:
        return "aff_only"
    if n:
        return "neg_only"
    return "neither"


def class_counts(answers, aff, neg, mode="substring"):
    c = Counter(classify(x, aff, neg, mode) for x in answers)
    return {k: c.get(k, 0) for k in CLASSES}


def top_answers(answers, k=10):
    """Most frequent answers, shown as repr so leading spaces and newlines stay visible."""
    return [[repr(a), n] for a, n in Counter(answers).most_common(k)]


def padded_flags(prompts, batch_size, attention_masks_fn):
    """Which prompts were padded when tokenized in consecutive batches of batch_size.

    attention_masks_fn(list_of_prompts) must return one attention mask (list of 0/1) per prompt,
    as tokenizer(prompts, padding=True) gives. A prompt is padded if its mask contains a 0.
    The eval DataLoaders use shuffle=False, so log order equals batch order.
    """
    flags = []
    for i in range(0, len(prompts), batch_size):
        masks = attention_masks_fn(prompts[i:i + batch_size])
        flags.extend(0 in list(m) for m in masks)
    return flags


def label_check(rows, aff):
    """Number of rows whose logged label differs from int(aff in answer.lower()) (expect 0)."""
    bad = 0
    for r in rows:
        bad += int(r["label"] != int(aff.lower() in r["answer"].lower()))
        bad += int(r["neg_label"] != int(aff.lower() in r["neg_answer"].lower()))
    return bad


def summarize_segment(rows, aff, neg, fact_padded=None, neg_padded=None, top_k=10):
    """Class counts, neither fractions, and top answers for one segment.

    Fact and negated-fact answers are reported separately and together. If padding flags are
    given (one per row, for the fact prompts and the negated prompts), the neither fraction is
    also split by padded versus unpadded prompt.
    """
    facts = [r["answer"] for r in rows]
    negs = [r["neg_answer"] for r in rows]
    both = facts + negs
    out = {"n_facts": len(rows), "n_answers": len(both), "label_mismatches": label_check(rows, aff)}
    for mode in ("substring", "word"):
        cc = {"fact": class_counts(facts, aff, neg, mode), "negated": class_counts(negs, aff, neg, mode),
              "all": class_counts(both, aff, neg, mode)}
        out[f"classes_{mode}"] = cc
        out[f"neither_fraction_{mode}"] = cc["all"]["neither"] / len(both) if both else None
    out["affirmative_scored"] = {"fact": sum(r["label"] for r in rows), "negated": sum(r["neg_label"] for r in rows)}
    out["top_answers"] = top_answers(both, top_k)
    out["top_answers_fact"] = top_answers(facts, top_k)
    out["top_answers_negated"] = top_answers(negs, top_k)
    if fact_padded is not None and neg_padded is not None:
        flags = list(fact_padded) + list(neg_padded)
        if len(flags) != len(both):
            raise ValueError("padding flags do not match the number of answers")
        by = {}
        for name, want in (("padded", True), ("unpadded", False)):
            sel = [a for a, f in zip(both, flags) if f == want]
            cc = class_counts(sel, aff, neg, "substring")
            by[name] = {"n": len(sel), "neither": cc["neither"],
                        "neither_fraction": cc["neither"] / len(sel) if sel else None,
                        "classes_substring": cc, "top_answers": top_answers(sel, 5)}
        out["by_padding"] = by
        out["padded_fraction"] = sum(flags) / len(flags) if flags else None
    return out
