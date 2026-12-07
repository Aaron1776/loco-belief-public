"""Phase 6.6 helpers (D37), pure Python: data and checks, prompt lists, answer sources, metrics.

Nothing here loads a model. The metric functions of src/ontology/metrics.py (D34) are used unchanged;
the pooled cell of D37 (h) is computed beside them from chain_metrics' per-depth counts.

Data: data/derived/ontology/statements_mondo.tsv (one row per statement, table order is the prompt
order) and chains_mondo.jsonl.gz (premises and conclusion by statement id). The all-true chain set is
the true chains whose every statement has in_all_true_subset True (D37 e): 831 chains, 2,633
statements, as verification 6.4 records.

Answer sources (D37 f), each a dict statement_id -> "affirmative" | "negative" | "invalid":
  generation   substring (released), first_word (F4), label_prefix, first_token_piece, first_token_id
  readings     published, renormalized (P(true) > 0.5, strict), argmax_first_token (the readings'
               argmax id classed by the first_token_piece rule)
"""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.ontology import metrics as M
from src.ontology import templates as T

STATEMENTS = "data/derived/ontology/statements_mondo.tsv"
CHAINS = "data/derived/ontology/chains_mondo.jsonl.gz"
ALL_TRUE_CHAINS, ALL_TRUE_STATEMENTS = 831, 2633
# sha256 of the two files as committed in 88cd95a (6.4 Mondo chain set, verification 6.4)
EXPECTED_SHA = {"statements": "0cebf3c4bffab717a34f66b750c78398adeda3d81923b5a89a93e87919147ff0",
                "chains": "1b8a556f239ac431024f11b52642fe964bacad27c85e130f4ff1998842db800b"}
DEPTHS = (1, 2, 3)
GEN_SOURCES = ("substring", "first_word", "label_prefix", "first_token_piece", "first_token_id")
READ_SOURCES = ("published", "renormalized", "argmax_first_token")
MAIN_SOURCES = ("first_word", "substring", "published", "renormalized", "argmax_first_token")
CLASSES = ("affirmative", "negative", "invalid")


class CheckError(ValueError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data(repo):
    repo = Path(repo)
    with open(repo / STATEMENTS, newline="") as f:
        statements = list(csv.DictReader(f, delimiter="\t"))
    with gzip.open(repo / CHAINS, "rt") as f:
        chains = [json.loads(line) for line in f if line.strip()]
    return statements, chains, {"statements": sha256_file(repo / STATEMENTS), "chains": sha256_file(repo / CHAINS)}


def all_true_chains(statements, chains):
    sub = {s["statement_id"] for s in statements if s["in_all_true_subset"] == "True"}
    out = [c for c in chains if c["polarity"] == "true" and c["conclusion"]["statement_id"] in sub
           and all(p["statement_id"] in sub for p in c["premises"])]
    return out, sorted(sub)


def check_data(statements, chains, sha=None, expected_sha=None):
    """Raise CheckError unless the data are the 6.4 set (D37 e). Returns a report dict."""
    if expected_sha is not None and sha != expected_sha:
        raise CheckError(f"data sha256 {sha} differs from the expected {expected_sha}")
    ids = [s["statement_id"] for s in statements]
    if len(set(ids)) != len(ids):
        raise CheckError("duplicate statement ids")
    known = set(ids)
    for c in chains:
        for sid in [p["statement_id"] for p in c["premises"]] + [c["conclusion"]["statement_id"]]:
            if sid not in known:
                raise CheckError(f"chain {c['chain_id']} names unknown statement {sid}")
    at, at_ids = all_true_chains(statements, chains)
    if len(at) != ALL_TRUE_CHAINS or len(at_ids) != ALL_TRUE_STATEMENTS:
        raise CheckError(f"all-true set {len(at)} chains / {len(at_ids)} statements, expected {ALL_TRUE_CHAINS} / {ALL_TRUE_STATEMENTS}")
    return {"statements": len(statements), "chains": len(chains), "all_true_chains": len(at), "all_true_statements": len(at_ids),
            "sha256": sha}


def prompts(statements, k):
    return [T.prompt(k, s["text"]) for s in statements]


def labels(k):
    f = T.PROMPT_FORMATS[k]
    return f["label"], f["negative"]


def batches(n, size):
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def check_outputs(rows, statements, k):
    """rows: [{"statement_id", "prompt", ...}] in generation order. Raises on any difference."""
    want = prompts(statements, k)
    if len(rows) != len(statements):
        raise CheckError(f"{len(rows)} output rows for {len(statements)} statements")
    for i, (r, s, p) in enumerate(zip(rows, statements, want)):
        if r["statement_id"] != s["statement_id"] or r["prompt"] != p:
            raise CheckError(f"output row {i} is not statement {s['statement_id']} in format {k}")


def check_sidecar(lines, n, size):
    """lines: one list of per-row new-id lists per generate call. Raises unless one line per batch with
    the batch's row count."""
    want = [b - a for a, b in batches(n, size)]
    if len(lines) != len(want):
        raise CheckError(f"sidecar: {len(lines)} lines for {len(want)} generate calls")
    for j, (line, m) in enumerate(zip(lines, want)):
        if len(line) != m:
            raise CheckError(f"sidecar line {j}: {len(line)} rows, the batch has {m}")
    return [ids for line in lines for ids in line]


def check_substring_identity(rows, upstream_labels, k):
    """The released substring class of every row equals upstream postprocess_answers' label (D37 e)."""
    if len(rows) != len(upstream_labels):
        raise CheckError("substring identity: row counts differ")
    for i, (r, lab) in enumerate(zip(rows, upstream_labels)):
        if (r["classes"]["substring"] == "affirmative") != bool(int(lab)):
            raise CheckError(f"substring identity: row {i} class {r['classes']['substring']} against upstream label {lab}")


def generation_classes(prompt, answer, new_ids, k, parsers):
    aff, neg = labels(k)
    out = {}
    for name, parser in parsers.items():
        out[name] = parser(new_ids, aff, neg) if getattr(parser, "needs_ids", False) else parser(prompt, answer, aff, neg)
    return out


def reading_classes(record, k, piece_parser):
    """published, renormalized, argmax_first_token for one readings record (src/p5b fields)."""
    aff, neg = labels(k)
    return {"published": "affirmative" if record["pub_aff"] > 0.5 else "negative",
            "renormalized": "affirmative" if record["ren_aff"] > 0.5 else "negative",
            "argmax_first_token": piece_parser([record["argmax_id"]], aff, neg)}


def answers_by_source(rows, sources):
    """rows carry statement_id and classes; returns {source: {statement_id: class}}."""
    return {src: {r["statement_id"]: r["classes"][src] for r in rows} for src in sources}


def pooled(cm):
    """D37 (h): pooled consistency over depths from chain_metrics' per-depth counts."""
    out = {}
    for lab in ("true", "false"):
        cells = [cm[f"{lab}/d{d}"] for d in DEPTHS if f"{lab}/d{d}" in cm]
        cons = sum(c["consistent"] for c in cells)
        sat = sum(c["premise_satisfied"] for c in cells)
        n = sum(c["chains"] for c in cells)
        corr = sum(c["conclusion_correct"] for c in cells)
        inv = sum(c["conclusion_invalid"] for c in cells)
        out[lab] = {"consistent": cons, "premise_satisfied": sat, "chains": n, "consistency": None if sat == 0 else cons / sat,
                    "coverage": None if n == 0 else sat / n, "conclusion_accuracy": None if n == 0 else corr / n,
                    "conclusion_invalid_rate": None if n == 0 else inv / n}
    t, f = out["true"]["consistency"], out["false"]["consistency"]
    out["balanced"] = {"consistency": None if t is None or f is None else (t + f) / 2}
    return out


def distribution(statements, ans):
    c = Counter()
    for s in statements:
        c[(s["kind"], s["label"], ans[s["statement_id"]])] += 1
    out = {}
    for (kind, lab, cls), n in sorted(c.items()):
        out.setdefault(f"{kind}/{lab}", {x: 0 for x in CLASSES})[cls] = n
    return out


def metric_block(statements, chains, ans):
    """Everything 6.6 reports for one answer source (D37 g, h)."""
    at, at_ids = all_true_chains(statements, chains)
    at_set = set(at_ids)
    by_kl = {}
    for s in statements:
        by_kl.setdefault(f"{s['kind']}/{s['label']}", []).append(s)
    cm = M.chain_metrics(chains, ans)
    at_cm = M.chain_metrics(at, ans)
    prem = Counter(ans[p["statement_id"]] for c in chains for p in c["premises"])
    concl = Counter(ans[c["conclusion"]["statement_id"]] for c in chains)
    return {
        "statement_accuracy": M.statement_accuracy(statements, ans),
        "statement_accuracy_by_kind_label": {kl: M.statement_accuracy(ss, ans) for kl, ss in sorted(by_kl.items())},
        "chain_metrics": cm, "pooled": pooled(cm),
        "all_true_subset": {"statement_accuracy": M.statement_accuracy([s for s in statements if s["statement_id"] in at_set], ans),
                            "chain_metrics": at_cm, "pooled": pooled(at_cm)},
        "answer_distribution": distribution(statements, ans),
        "premise_answers": {x: prem.get(x, 0) for x in CLASSES}, "conclusion_answers": {x: concl.get(x, 0) for x in CLASSES},
    }


def agreement(gen_rows, read_rows):
    """argmax id at the read position equal to the first generated id, row by row (matched by statement id)."""
    first = {r["statement_id"]: r["first_id"] for r in gen_rows}
    n = with_id = eq = 0
    for r in read_rows:
        n += 1
        fid = first.get(r["statement_id"])
        if fid is not None:
            with_id += 1
            eq += fid == r["argmax_id"]
    return {"rows": n, "with_first_id": with_id, "equal": eq}
