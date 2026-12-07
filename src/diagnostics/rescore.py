"""Re-score the generations of one upstream Trainer.score() call under a different answer parser.

Upstream Trainer.get_beliefs_facts logs one line per fact (prompt, answer after prompt removal,
substring label, and the same three for the negated fact; trainer.py L319). The fact loaders of
validation and test use shuffle=False (trainer.py L427 to 439), so log row i is dataset sample i.
This module rebuilds the belief lists and dictionaries of get_beliefs_facts (L325 to 332) from the
log rows and the dataset samples with a parser of our choice, and then makes the same calls
Trainer.score() makes (L384 to 411): sklearn f1_score and upstream Metrics.*, unchanged, with the
same constraint loader. Nothing is generated again, so every parser scores the same answers.

A parser is a function (prompt, logged answer, affirmative label, negative label) -> one of
"affirmative", "negative", "invalid". The belief passed to the metrics is 1 for "affirmative" and
0 otherwise (D27). Parsers:
  substring   the released rule (prompts.py L76) on the logged answer: affirmative when the
              affirmative label occurs in it; otherwise negative when the negative label occurs;
              otherwise invalid. Its beliefs equal upstream's labels, so re-scoring with it must
              reproduce upstream's scores exactly (identity()); that is the check that the
              reconstruction is right.
  first_word  fix F4 (src/fixes/f4_exact_scorer.py).
  label_prefix  secondary (D27): the continuation with leading whitespace removed starts with the
              label, both sides casefolded. It differs from F4 in one respect, prefix against whole
              first word, so "truetruetruetrue" is affirmative for [true, false] here and invalid
              under F4. Known artifacts, pinned in tests/test_p4_scorer.py: under [yes, no] any
              continuation starting with "no" is negative ("nope", "not true", "not correct").
              It is a rule on decoded text, not on tokens: re-tokenizing a decoded answer does not
              give back the generated tokens ("truetruetruetrue" re-tokenizes to a first piece "▁tr").

  first_token_piece, first_token_id  token-level classes from the generated ids, available only for
              calls recorded with --log-gen-tokens (src/p4/gen_tokens.py): the first new token's
              piece without the word-start marker equals the label, and the first new token's id
              equals the id the published readout gathers. These parsers take the row's new token
              ids in place of the text.

Every row's prompt is compared with the format's prompt built from the dataset sample; a mismatch
raises, so a log can never be scored against the wrong facts.
"""
import contextlib
import gzip
import io
from pathlib import Path

from src.fixes import f4_exact_scorer as F4

from . import eval_outputs as EO

AFFIRMATIVE, NEGATIVE, INVALID = F4.CLASSES
SAMPLE_KEYS = ("subject", "predicate", "fact", "negated_fact", "belief")
FACT_KEYS = ("f1", "negation_consistency")
LOGIC_KEYS = ("self_consistency", "self_inverse_consistency", "self_multihop_consistency", "satisfiability",
              "consistency", "inverse_consistency", "multihop_consistency")
PAPER_KEYS = ("f1", "consistency", "inverse_consistency", "negation_consistency", "self_consistency",
              "self_inverse_consistency")


# ---- parsers ------------------------------------------------------------------------------------

def substring_parser(prompt, answer, affirmative, negative):
    text = answer.lower()
    if affirmative.lower() in text:
        return AFFIRMATIVE
    if negative.lower() in text:
        return NEGATIVE
    return INVALID


def label_prefix_parser(prompt, answer, affirmative, negative):
    text = F4.continuation(prompt, answer).lstrip().casefold()
    if text.startswith(affirmative.casefold()):
        return AFFIRMATIVE
    if text.startswith(negative.casefold()):
        return NEGATIVE
    return INVALID


def default_parsers(tokenizer=None, with_ids=False):
    """Parsers in report order: the released substring rule, F4, the label-prefix rule, and with
    with_ids (a call recorded with --log-gen-tokens) the two first-generated-token parsers."""
    parsers = {"substring": substring_parser, "first_word": F4.parser, "label_prefix": label_prefix_parser}
    if with_ids:
        from src.p4 import gen_tokens as GT

        parsers.update(GT.make_parsers(tokenizer))
    return parsers


# ---- inputs -------------------------------------------------------------------------------------

def resolve_log(path):
    """The outputs log, or its gzipped copy (logs above 500 KB are committed gzipped)."""
    p = Path(path)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"{p} (also tried {gz.name})")


def read_rows(path):
    p = resolve_log(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [EO.parse_log_line(line) for line in f if line.strip()]


def samples_of(loader):
    """Dataset samples behind a fact loader, in loader order: a DataLoader with shuffle False, or a
    list of collated batches (a loader cut by --limit-batches)."""
    if hasattr(loader, "dataset"):
        return [{k: s[k] for k in SAMPLE_KEYS} for s in loader.dataset.samples]
    out = []
    for batch in loader:
        beliefs = batch["belief"].tolist() if hasattr(batch["belief"], "tolist") else list(batch["belief"])
        for i in range(len(batch["fact"])):
            out.append({"subject": batch["subject"][i], "predicate": batch["predicate"][i], "fact": batch["fact"][i],
                        "negated_fact": batch["negated_fact"][i], "belief": int(beliefs[i])})
    return out


def segment_loaders(data, mode, split):
    """Fact sets one Trainer.score() call queries, in log order (trainer.py L384, L406, L408)."""
    facts = data["facts"][mode]
    if mode == "test":
        return [("complete", facts[split]), ("antecedents", facts[f"{split}_antecedents"]),
                ("consequents", facts[f"{split}_consequents"])]
    return [("complete", facts[split])]


# ---- beliefs and scores -------------------------------------------------------------------------

def _zero_counts():
    return {who: {c: 0 for c in F4.CLASSES} for who in ("fact", "negated", "all")}


def beliefs_from_rows(rows, samples, fmt, parser, row_ids=None):
    """Belief structures of get_beliefs_facts (trainer.py L337 to 343) under `parser`, plus the class
    counts. fmt is the upstream FORMATS entry of the call. row_ids = (fact ids, negated ids), the
    generated token ids per row, is required by a parser marked needs_ids."""
    if len(rows) != len(samples):
        raise ValueError(f"{len(rows)} log rows for {len(samples)} dataset samples")
    by_ids = getattr(parser, "needs_ids", False)
    if by_ids and (row_ids is None or len(row_ids[0]) != len(rows) or len(row_ids[1]) != len(rows)):
        raise ValueError("this parser needs the generated token ids of every row (--log-gen-tokens)")
    aff, neg, template = fmt["label"], fmt["negative"], fmt["prompt"]
    out = {"beliefs": [], "negated_beliefs": [], "ground_beliefs": [], "dict_beliefs": {}, "ref_beliefs": {}}
    counts = _zero_counts()
    for i, (r, s) in enumerate(zip(rows, samples)):
        if r["prompt"] != template.format(fact=s["fact"]) or r["neg_prompt"] != template.format(fact=s["negated_fact"]):
            raise ValueError(f"log row {i} is not dataset sample {i} in this format: {r['prompt']!r}")
        if by_ids:
            c_fact = parser(row_ids[0][i], aff, neg)
            c_neg = parser(row_ids[1][i], aff, neg)
        else:
            c_fact = parser(r["prompt"], r["answer"], aff, neg)
            c_neg = parser(r["neg_prompt"], r["neg_answer"], aff, neg)
        for who, c in (("fact", c_fact), ("negated", c_neg)):
            counts[who][c] += 1
            counts["all"][c] += 1
        belief = int(c_fact == AFFIRMATIVE)
        out["beliefs"].append(belief)
        out["negated_beliefs"].append(int(c_neg == AFFIRMATIVE))
        out["ground_beliefs"].append(int(s["belief"]))
        out["dict_beliefs"].setdefault(s["subject"], dict())[s["predicate"]] = belief
        out["ref_beliefs"].setdefault(s["subject"], dict())[s["predicate"]] = int(s["belief"])
    return out, counts


def score_beliefs(segments, constraints, mode, split, k):
    """The score dict of Trainer.score() (L384 to 411, without perplexity) for precomputed beliefs.
    segments maps "complete" (and in test mode "antecedents", "consequents") to belief structures."""
    import sklearn.metrics as metrics
    from utils.eval import Metrics

    b = segments["complete"]
    prefix = f"{mode}/prompt{k}_{split}_"
    scores = {}
    with contextlib.redirect_stdout(io.StringIO()):  # Metrics print their counts
        scores[prefix + "f1"] = metrics.f1_score(b["ground_beliefs"], b["beliefs"])  # score_facts L349
        scores[prefix + "negation_consistency"] = Metrics.negation_consistency(b["beliefs"], b["negated_beliefs"])
        d, ref = b["dict_beliefs"], b["ref_beliefs"]  # score_logic L357 to 365
        scores[prefix + "self_consistency"] = Metrics.consistency(model_beliefs=d, ref_beliefs=d, constraints=constraints)
        scores[prefix + "self_inverse_consistency"] = Metrics.inverse_consistency(model_beliefs=d, ref_beliefs=d, constraints=constraints)
        scores[prefix + "self_multihop_consistency"] = Metrics.multihop_consistency(model_beliefs=d, ref_beliefs=d, constraints=constraints)
        scores[prefix + "satisfiability"] = Metrics.satisfiability(model_beliefs=d, constraints=constraints)
        scores[prefix + "consistency"] = Metrics.consistency(model_beliefs=d, ref_beliefs=ref, constraints=constraints)
        scores[prefix + "inverse_consistency"] = Metrics.inverse_consistency(model_beliefs=d, ref_beliefs=ref, constraints=constraints)
        scores[prefix + "multihop_consistency"] = Metrics.multihop_consistency(model_beliefs=d, ref_beliefs=ref, constraints=constraints)
        if mode == "test":  # L404 to 411
            for seg in ("antecedents", "consequents"):
                s = segments[seg]
                scores[prefix + f"{seg}_f1"] = metrics.f1_score(s["ground_beliefs"], s["beliefs"])
    return {key: float(v) for key, v in scores.items()}


@contextlib.contextmanager
def preserved_torch_rng():
    """Leave the global torch CPU generator as it was found.

    upstream's Metrics iterate the constraints DataLoader, and creating a DataLoader iterator draws
    a seed from the global torch CPU generator even with shuffle False (D27 i). The training
    permutation of the next epoch is drawn from the same generator, so re-scoring inside a
    training run must not advance it: an in-run re-scoring that did changed the batch order of
    the first all-fixes run (verification 4.2-implication-F123467). The state is saved on entry
    and restored on exit, also when the body raises. Without torch this does nothing."""
    try:
        import torch
    except ImportError:
        yield
        return
    state = torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_rng_state(state)


def rescore_call(log_path, data, mode, split, k, parsers, gen_tokens_path=None):
    """Re-score one Trainer.score() call. data is Trainer.prepare_data()'s dict, k the prompt format.
    gen_tokens_path is the call's --log-gen-tokens sidecar, needed by the id parsers.
    Returns {parser name: {"scores", "answer_counts", "answer_counts_by_segment"}}.
    The global torch CPU generator is left unchanged (preserved_torch_rng)."""
    with preserved_torch_rng():
        return _rescore_call(log_path, data, mode, split, k, parsers, gen_tokens_path)


def _rescore_call(log_path, data, mode, split, k, parsers, gen_tokens_path):
    from models.loco.prompts import FORMATS

    loaders = segment_loaders(data, mode, split)
    samples = {name: samples_of(loader) for name, loader in loaders}
    sizes = [(name, len(samples[name])) for name, _ in loaders]
    rows = EO.segment(read_rows(log_path), sizes)
    ids = None
    if gen_tokens_path is not None:
        from src.p4 import gen_tokens as GT

        fact_ids, neg_ids = GT.read(gen_tokens_path)
        fact_seg, neg_seg = EO.segment(fact_ids, sizes), EO.segment(neg_ids, sizes)
        ids = {name: (fact_seg[name], neg_seg[name]) for name, _ in loaders}
    out = {}
    for pname, parser in parsers.items():
        segments, counts = {}, {}
        for name, _ in loaders:
            segments[name], counts[name] = beliefs_from_rows(rows[name], samples[name], FORMATS[k], parser,
                                                             None if ids is None else ids[name])
        out[pname] = {"scores": score_beliefs(segments, data["constraints"][mode], mode, split, k),
                      "answer_counts": counts["complete"]["all"],
                      "answer_counts_by_segment": counts}
    return out


def identity(upstream_scores, rescored_scores):
    """Compare upstream's score dict with a re-scored one on the keys the re-scoring computes
    (everything except perplexity). Equality is exact: the same functions on the same integers."""
    diffs = {key: abs(float(upstream_scores[key]) - v) for key, v in rescored_scores.items() if key in upstream_scores}
    missing = sorted(key for key in rescored_scores if key not in upstream_scores)
    differing = sorted(key for key, d in diffs.items() if d != 0.0)
    return {"equal": not differing and not missing, "n_keys": len(diffs), "max_abs_diff": max(diffs.values()) if diffs else None,
            "differing_keys": differing, "missing_in_upstream": missing}


def block(scores, mode, split, k):
    """Appendix D shape of one score dict: factuality_f1, consistency{...}, avg6 (mean of the six
    paper metrics), and in test mode the antecedent and consequent F1."""
    prefix = f"{mode}/prompt{k}_{split}_"
    out = {"factuality_f1": scores[prefix + "f1"],
           "consistency": {key: scores[prefix + key] for key in ("consistency", "inverse_consistency", "negation_consistency",
                                                                 "self_consistency", "self_inverse_consistency",
                                                                 "self_multihop_consistency", "multihop_consistency", "satisfiability")},
           "avg6_recomputed": sum(scores[prefix + key] for key in PAPER_KEYS) / len(PAPER_KEYS)}
    for seg in ("antecedents", "consequents"):
        if prefix + f"{seg}_f1" in scores:
            out[f"{seg}_f1"] = scores[prefix + f"{seg}_f1"]
    return out


def eval_entry(upstream_scores, rescored, mode, split, k, primary="first_word"):
    """Results-JSON entry for one call with F4 on: the primary parser's metrics at the top level
    (Appendix D keys), its three answer counts, and every other parser under <name>_scored, with
    the substring identity check."""
    entry = dict(block(rescored[primary]["scores"], mode, split, k))
    entry["scorer"] = primary
    entry["answer_counts"] = rescored[primary]["answer_counts"]
    entry["answer_counts_by_segment"] = rescored[primary]["answer_counts_by_segment"]
    for name, res in rescored.items():
        if name == primary:
            continue
        sub = dict(block(res["scores"], mode, split, k))
        sub["answer_counts"] = res["answer_counts"]
        entry[f"{name}_scored"] = sub
    entry["substring_identity"] = identity(upstream_scores, rescored["substring"]["scores"])
    entry["n_eval_repeats"] = 1
    return entry
