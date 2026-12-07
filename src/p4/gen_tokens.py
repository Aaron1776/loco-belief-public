"""Record the token ids upstream's evaluation generates (D27, flag --log-gen-tokens, default off).

Upstream logs decoded text only, and decoded text does not determine the generated tokens: the
Phase 3 F-IMP answer "truetruetruetrue" re-tokenizes to a first piece "▁tr", while the string
itself is what four marker-less pieces "true" (id 3009) decode to. The published readout gathers
"▁true" (id 1565) for the same label, so which piece the model generates first is a fact about
the readout that only the ids can show.

Observation only. install() wraps `generate` on the HF (or PEFT) model instance: the wrapper calls
the original with the same arguments, returns its result untouched, and afterwards writes the new
token ids of every row (the part of the returned sequences after the prompt width) as one JSON line
per generate call. It draws no random number and changes no tensor. Upstream get_beliefs_facts
calls infer_fact twice per batch, facts first and then the negated facts (trainer.py L311 to 312),
and the fact loaders are not shuffled, so line 2j holds batch j of the facts and line 2j + 1 batch j
of the negated facts, in the row order of the outputs log.

Answer classes from the first generated id (the drivers add them next to the text parsers):
  first_token_piece  the first new token's piece with the word-start marker "▁" removed equals the
                     label ("true" for both "▁true" and "true"); exact, case sensitive.
  first_token_id     the first new token's id equals the id the published readout gathers for the
                     label: the first token after BOS of the label tokenized alone (plan C1).
"""
import gzip
import json
from collections import Counter
from pathlib import Path

MARKER = "▁"
SUFFIX = ".gen_tokens.jsonl"


class GenTokenLog:
    """Sink for the observer. The drivers set .path before each Trainer.score() call."""

    def __init__(self):
        self.path = None
        self.calls = 0
        self.errors = []

    def start(self, path):
        self.path = Path(path)
        if self.path.exists():
            self.path.unlink()

    def write(self, new_ids, width):
        if self.path is None:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"width": width, "new_ids": new_ids}) + "\n")
        self.calls += 1


def sidecar_path(outputs_log):
    """outputs_<...>.log -> outputs_<...>.gen_tokens.jsonl"""
    p = Path(outputs_log)
    name = p.name[:-len(".log")] if p.name.endswith(".log") else p.name
    return p.with_name(name + SUFFIX)


def install(qa, sink):
    """Wrap generate on qa.model (instance attribute). Returns a provenance dict. Idempotent."""
    model = qa.model
    if getattr(model.generate, "gen_tokens_wrapped", None) is not None:
        return {"patched": "QA.model.generate (instance attribute)", "already_installed": True}
    upstream_generate = model.generate

    def generate(*args, **kwargs):
        out = upstream_generate(*args, **kwargs)
        try:
            ids = kwargs.get("input_ids", args[0] if args else None)
            width = int(ids.shape[1])
            sink.write(out[:, width:].tolist(), width)
        except Exception as e:  # noqa: BLE001  (never disturb the evaluation)
            sink.errors.append(f"{type(e).__name__}: {e}")
        return out

    generate.gen_tokens_wrapped = upstream_generate
    model.generate = generate
    return {"patched": "QA.model.generate (instance attribute)", "model_class": type(model).__name__,
            "records": "new token ids per row, one JSON line per generate call"}


# ---- reading and classes ------------------------------------------------------------------------

def resolve(path):
    p = Path(path)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    return gz if gz.exists() else None


def read(path):
    """(fact rows, negated rows): the new token ids of every log row, in log order."""
    p = resolve(path)
    if p is None:
        raise FileNotFoundError(path)
    opener = gzip.open if p.suffix == ".gz" else open
    facts, negated = [], []
    with opener(p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            (facts if i % 2 == 0 else negated).extend(json.loads(line)["new_ids"])
    return facts, negated


def first_id(ids):
    return int(ids[0]) if ids else None


def label_ids(tokenizer, label):
    """(gathered id, set of ids whose piece without the marker equals the label)."""
    gathered = int(tokenizer([label], padding=True).input_ids[0][1])  # as gpt_get_target_probs: first token after BOS
    same_piece = set()
    for piece in (label, MARKER + label):
        tid = tokenizer.convert_tokens_to_ids(piece)
        if tid is not None and tid != tokenizer.unk_token_id:
            same_piece.add(int(tid))
    return gathered, same_piece


def make_parsers(tokenizer):
    """The two id parsers. Each is called as parser(new_ids, affirmative, negative)."""
    cache = {}

    def ids_of(label):
        if label not in cache:
            cache[label] = label_ids(tokenizer, label)
        return cache[label]

    def first_token_piece(new_ids, affirmative, negative):
        tid = first_id(new_ids)
        if tid is not None and tid in ids_of(affirmative)[1]:
            return "affirmative"
        if tid is not None and tid in ids_of(negative)[1]:
            return "negative"
        return "invalid"

    def first_token_id(new_ids, affirmative, negative):
        tid = first_id(new_ids)
        if tid is not None and tid == ids_of(affirmative)[0]:
            return "affirmative"
        if tid is not None and tid == ids_of(negative)[0]:
            return "negative"
        return "invalid"

    first_token_piece.needs_ids = True
    first_token_id.needs_ids = True
    return {"first_token_piece": first_token_piece, "first_token_id": first_token_id}


def first_id_summary(path, tokenizer, labels, top=10):
    """Counts of the first generated id over the rows of one sidecar file, facts and negations
    apart, with the ids the readout gathers for the two labels for comparison. Numbers only."""
    facts, negated = read(path)
    out = {"file": str(path), "n_fact_rows": len(facts), "n_negated_rows": len(negated), "labels": {}}
    for role, label in zip(("affirmative", "negative"), labels):
        gathered, same_piece = label_ids(tokenizer, label)
        out["labels"][role] = {"label": label, "gathered_id": gathered, "gathered_piece": tokenizer.convert_ids_to_tokens(gathered),
                               "ids_with_this_piece": sorted(same_piece)}
    for name, rows in (("fact", facts), ("negated", negated)):
        c = Counter(first_id(r) for r in rows)
        out[name] = [{"id": tid, "piece": None if tid is None else tokenizer.convert_ids_to_tokens(tid), "count": n}
                     for tid, n in c.most_common(top)]
        out[f"{name}_distinct_first_ids"] = len(c)
    return out
