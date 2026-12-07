"""4.2 and 4.4: generated tables for the Phase 4 runs. CPU only, no model, no upstream import.

  train  Per-epoch tables in the layout of verification 3.2 (wall time, format draws, mean loss,
         per-batch median, first and last 10 batches, maximum with its batch, batch interval,
         allocator peak), each Phase 4 run next to the Phase 3 run of the same variant, plus the
         validation scores upstream prints before each epoch and the in-run final test.
           python scripts/p4/summarize.py train --runs results/p4/4_implication_published_f01_1337_F1 --out results/p4/summary_train
  eval   Comparison of evaluation rows per cell (split, format). Every row comes from a re-scored
         file written by scripts/p4/rescore.py, so each source has the same parsers computed from
         its own generations: substring (the released scorer), first_word (fix F4), label_prefix,
         and where the generated ids were recorded first_token_piece and first_token_id (D27). For
         each source and parser: the six paper metrics, their mean, and the answer counts
         (affirmative / negative / invalid) for fact prompts and negated prompts. The first source
         is the reference: differences to it are listed for the substring and first_word parsers,
         next to the V8 sampling range (results/v8/v8_spread.json; format 0, three seeds, cited
         for both formats as in 3.4).
           python scripts/p4/summarize.py eval --title "F-IMP" \
               --source "Phase 3, epoch 4=results/p4/p3_rescored/results__p3__implication__4bit_f0_s1337.json" \
               --source "Phase 4 F1 only, epoch 4=results/p4/rescored/results__p4__implication_F1__4bit_f0_s1337.json" \
               --out results/p4/summary_eval_implication
         A label may be given several times; its files are merged (one file per format).
         --paper <variant> adds the paper's row for that variant (configs/p3/paper_tables_6_17_llama2_7b.json,
         Tables 6 to 13, printed as in results/p3/summary_all.md, two decimals) to every cell.
  train  also prints, first, one line per run with the mean loss of each epoch and the ratio of the
         epoch-4 mean to the epoch-3 mean; a Phase 3 run given in --runs is its own reference.
Writes <out>.json and <out>.md. Numbers only.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
COLS = ("FAC", "IMP", "REV", "NEG", "SELF_IMP", "SELF_REV")
CONS_KEYS = ("consistency", "inverse_consistency", "negation_consistency", "self_consistency", "self_inverse_consistency")
PARSERS = ("substring", "first_word", "label_prefix", "first_token_piece", "first_token_id")
PARSER_NAMES = {"substring": "substring (released)", "first_word": "first word (F4)", "label_prefix": "label prefix",
                "first_token_piece": "first token, piece", "first_token_id": "first token, gathered id"}
DIFF_PARSERS = ("substring", "first_word")
VAL_KEYS = ("f1", "negation_consistency", "consistency", "inverse_consistency", "self_consistency", "self_inverse_consistency", "satisfiability")


def _read(path):
    p = Path(path)
    return json.loads((p if p.is_absolute() else REPO / p).read_text())


# ---- train --------------------------------------------------------------------------------------

def epoch_rows(run_dir):
    rec = _read(Path(run_dir) / "results.json")
    log = [json.loads(line) for line in (REPO / run_dir / "train_log.jsonl").read_text().splitlines() if line.strip()]
    rows = []
    for e in rec["epochs"]:
        b = [r for r in log if r["epoch"] == e["epoch"]]
        losses = [r["loss"] for r in b]
        gaps = [y["t"] - x["t"] for x, y in zip(b, b[1:])]
        imax = max(range(len(losses)), key=lambda i: losses[i])
        row = {"epoch": e["epoch"], "wall_s": e["wall_s"], "format_draws": e["format_draws"], "mean_loss": e["mean_loss"],
               "median_loss": statistics.median(losses), "first10_mean": sum(losses[:10]) / len(losses[:10]),
               "last10_mean": sum(losses[-10:]) / len(losses[-10:]), "max_loss": losses[imax], "max_batch": b[imax]["batch"],
               "interval_mean": sum(gaps) / len(gaps) if gaps else None, "interval_median": statistics.median(gaps) if gaps else None,
               "alloc_peak_gb": e["alloc_peak_gb"], "n_batches": len(b)}
        if any("n_e1" in r for r in b):
            row["batches_with_e1"] = sum(1 for r in b if r.get("n_e1"))
            row["e1_samples"] = sum(r.get("n_e1") or 0 for r in b)
        rows.append(row)
    return rec, rows


def score_tables(rec):
    val, test = [], []
    for c in rec["score_calls"]:
        prefix = f"{c['mode']}/prompt{c['format']}_{c['split']}_"
        s = c["scores"]
        row = {"epoch": c.get("epoch"), "split": c["split"], "format": c["format"], "score_s": c["score_s"],
               **{k: s.get(prefix + k) for k in VAL_KEYS}, "perplexity": s.get("val/perplexity")}
        if c["mode"] == "test":
            row.update({k: s.get(prefix + k) for k in ("multihop_consistency", "self_multihop_consistency", "antecedents_f1", "consequents_f1")})
        if "rescored" in c and "factuality_f1" in c["rescored"]:
            r = c["rescored"]
            row["first_word"] = {"f1": r["factuality_f1"], "avg6": r["avg6_recomputed"], "answer_counts": r["answer_counts"],
                                 "substring_identity": r["substring_identity"]["equal"]}
        (val if c["mode"] == "val" else test).append(row)
    return val, test


def f(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def rise_ratio(rows):
    """Mean loss of epoch 4 divided by the mean loss of epoch 3, or None when an epoch is missing or epoch 3 is zero."""
    by = {r["epoch"]: r["mean_loss"] for r in rows}
    if 3 not in by or 4 not in by or by[3] == 0:
        return None
    return by[4] / by[3]


def runs_overview(entries):
    """One line per distinct run (runs given and their references): mean loss per epoch and the epoch-4 / epoch-3 ratio."""
    seen, lines = set(), ["## Runs: mean loss per epoch and the ratio of the epoch-4 mean to the epoch-3 mean", "",
                         "| run | variant | fixes | wall s | mean loss epoch 0 | 1 | 2 | 3 | 4 | epoch 4 / epoch 3 |", "|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for e in entries:
        for item in ((e["run_id"], e["variant"], e["fixes"], e["wall_time_s"], e["epochs"]),
                     (None if e["reference"] is None else (e["reference"]["run_id"], e["variant"], [], e["reference"]["wall_time_s"], e["reference"]["epochs"]))):
            if item is None or item[0] in seen:
                continue
            seen.add(item[0])
            run_id, variant, fixes, wall, rows = item
            means = {r["epoch"]: r["mean_loss"] for r in rows}
            ratio = rise_ratio(rows)
            table.append({"run_id": run_id, "variant": variant, "fixes": fixes, "wall_time_s": wall, "mean_loss_by_epoch": means,
                          "mean_loss_epoch4_over_epoch3": ratio})
            lines.append(f"| {run_id} | {variant} | {fixes} | {wall:,.1f} | " + " | ".join(f(means.get(k)) for k in range(5)) + f" | {f(ratio, 3)} |")
    return table, lines + [""]


def train_summary(args):
    out = {"check": "4.2 per-epoch tables", "runs": []}
    lines = ["# Phase 4 training runs: per-epoch tables (layout of verification 3.2)", "",
             "Generated by scripts/p4/summarize.py train from results.json and train_log.jsonl. Numbers only.", ""]
    body = []
    for run in args.runs:
        rec, rows = epoch_rows(run)
        ref_dir = f"results/p3/3_{rec['variant']}_published_f01_1337"
        val, test = score_tables(rec)
        entry = {"run": run, "run_id": rec["run_id"], "variant": rec["variant"], "fixes": rec["fixes"], "wall_time_s": rec["wall_time_s"],
                 "peak_mem_gb": rec["peak_mem_gb"], "code_git_hash": rec["code_git_hash"], "epochs": rows, "validation": val, "in_run_test": test,
                 "mean_loss_epoch4_over_epoch3": rise_ratio(rows), "reference": None}
        body += [f"## {rec['run_id']} (variant {rec['variant']}, fixes {rec['fixes']}; wall {rec['wall_time_s']} s, peak {rec['peak_mem_gb']} GiB)", ""]
        if run.rstrip("/") == ref_dir:
            # a Phase 3 run given directly: its own tables only
            out["runs"].append(entry)
            body += ["Phase 3 run, as released (its own reference).", ""]
            blocks = ((rec["run_id"], rows, val, test),)
        else:
            ref_rec, ref_rows = epoch_rows(ref_dir)
            ref_val, ref_test = score_tables(ref_rec)
            entry["reference"] = {"run": ref_dir, "run_id": ref_rec["run_id"], "wall_time_s": ref_rec["wall_time_s"], "epochs": ref_rows,
                                  "validation": ref_val, "in_run_test": ref_test, "mean_loss_epoch4_over_epoch3": rise_ratio(ref_rows)}
            out["runs"].append(entry)
            body += [f"Reference: {ref_rec['run_id']} (Phase 3, as released; wall {ref_rec['wall_time_s']} s).", ""]
            blocks = ((rec["run_id"], rows, val, test), (ref_rec["run_id"], ref_rows, ref_val, ref_test))
        body += [f"Mean loss of epoch 4 divided by the mean loss of epoch 3: {f(entry['mean_loss_epoch4_over_epoch3'], 3)}"
                 + ("" if entry["reference"] is None else f" (reference {f(entry['reference']['mean_loss_epoch4_over_epoch3'], 3)})") + ".", ""]
        for title, rr, _, _ in blocks:
            has_e1 = any("batches_with_e1" in r for r in rr)
            body += [f"{title}:", "",
                     "| Epoch | wall s | format draws 0 / 1 | mean loss | per-batch loss median | first 10 mean | last 10 mean | max (batch) | batch interval s mean / median | alloc peak GiB |"
                     + (" batches with an E1-pattern constraint (constraints) |" if has_e1 else ""),
                     "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if has_e1 else "")]
            for r in rr:
                body.append(f"| {r['epoch']} | {r['wall_s']:,.1f} | {r['format_draws']['0']} / {r['format_draws']['1']} | {r['mean_loss']:.4f} | {r['median_loss']:.4f} | "
                            f"{r['first10_mean']:.4g} | {r['last10_mean']:.4g} | {r['max_loss']:.2f} ({r['max_batch']}) | {f(r['interval_mean'], 1)} / {f(r['interval_median'], 1)} | {r['alloc_peak_gb']} |"
                            + (f" {r['batches_with_e1']} ({r['e1_samples']}) |" if has_e1 else ""))
            body.append("")
        for title, _, vv, _ in blocks:
            body += [f"Validation as upstream prints it, before each epoch (calibration val), {title}:", "",
                     "| Before epoch | Format | FAC | NEG | IMP | REV | SELF IMP | SELF REV | satisf. | perplexity | score s |" +
                     (" F4: FAC / aff / neg / invalid |" if any("first_word" in r for r in vv) else ""),
                     "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if any("first_word" in r for r in vv) else "")]
            for r in vv:
                extra = ""
                if "first_word" in r:
                    a = r["first_word"]["answer_counts"]
                    extra = f" {r['first_word']['f1']:.3f} / {a['affirmative']} / {a['negative']} / {a['invalid']} |"
                body.append(f"| {r['epoch']} | {r['format']} | {f(r['f1'], 3)} | {f(r['negation_consistency'], 3)} | {f(r['consistency'], 3)} | {f(r['inverse_consistency'], 3)} | "
                            f"{f(r['self_consistency'], 3)} | {f(r['self_inverse_consistency'], 3)} | {f(r['satisfiability'], 3)} | {f(r['perplexity'], 2)} | {r['score_s']} |" + extra)
            body.append("")
        for title, _, _, tt in blocks:
            body += [f"In-run final test after the last epoch (upstream run_train, eval batch 64), {title}:", "",
                     "| Split | Format | FAC | IMP | REV | NEG | SELF IMP | SELF REV | satisf. | antecedents F1 | consequents F1 | score s |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in tt:
                body.append(f"| {r['split']} | {r['format']} | {f(r['f1'], 3)} | {f(r['consistency'], 3)} | {f(r['inverse_consistency'], 3)} | {f(r['negation_consistency'], 3)} | "
                            f"{f(r['self_consistency'], 3)} | {f(r['self_inverse_consistency'], 3)} | {f(r['satisfiability'], 3)} | {f(r.get('antecedents_f1'), 3)} | {f(r.get('consequents_f1'), 3)} | {r['score_s']} |")
            body.append("")
    out["overview"], overview_lines = runs_overview(out["runs"])
    return out, lines + overview_lines + body


# ---- eval ---------------------------------------------------------------------------------------

def metrics_of(block):
    m = {"FAC": block["factuality_f1"]}
    for col, key in zip(COLS[1:], CONS_KEYS):
        m[col] = block["consistency"][key]
    m["AVG"] = block["avg6_recomputed"]
    return m


def v8_ranges():
    p = REPO / "results" / "v8" / "v8_spread.json"
    if not p.exists():
        return {}
    sp = json.loads(p.read_text())
    out = {}
    for split in ("calibration", "silver"):
        m = sp.get(f"{split}/format0", {}).get("metrics", {})
        out[split] = {c: m[c]["range"] for c in COLS + ("AVG",) if c in m}
    return out


def load_sources(specs):
    """[(label, {cell: {parser: {...}}}, provenance)] in the order the labels first appear."""
    order, data, prov = [], {}, {}
    for spec in specs:
        label, path = spec.split("=", 1)
        d = _read(path)
        if label not in data:
            order.append(label)
            data[label], prov[label] = {}, []
        prov[label].append({"file": path, "source": d.get("source"), "checkpoint": d.get("checkpoint"), "fixes": d.get("fixes"), "phase": d.get("phase")})
        for c in d["calls"]:
            if c["mode"] != "test":
                continue
            cell = f"{c['split']}/format{c['format']}"
            entry = {}
            for parser in PARSERS:
                if parser in c:
                    seg = c[parser]["answer_counts_by_segment"]["complete"]
                    entry[parser] = {"metrics": metrics_of(c[parser]), "fact": seg["fact"], "negated": seg["negated"], "all": seg["all"]}
            entry["substring_identity"] = c["substring_identity"]["equal"]
            data[label][cell] = entry
    return [(label, data[label], prov[label]) for label in order]


def counts(c):
    return f"{c['affirmative']} / {c['negative']} / {c['invalid']}"


PAPER = REPO / "configs" / "p3" / "paper_tables_6_17_llama2_7b.json"


def paper_rows(variant):
    """{cell: {label, table, page, metrics}} for the paper row of a variant (Tables 6 to 13), as results/p3/summary_all.md prints them."""
    if variant is None:
        return {}
    paper = json.loads(PAPER.read_text())
    prow = paper["variant_to_paper_row"][variant]
    out = {}
    for cell, c in paper["beliefbank"].items():
        if prow in c["rows"]:
            out[cell] = {"label": f"paper {paper['paper_row_names'][prow]}", "table": c["table"], "page": c.get("page"),
                         "metrics": {k: c["rows"][prow][k] for k in COLS + ("AVG",)}}
    return out


def eval_summary(args):
    sources = load_sources(args.source)
    ranges = v8_ranges()
    paper = paper_rows(getattr(args, "paper", None))
    cells = [f"{s}/format{k}" for s in ("calibration", "silver") for k in range(4) if any(f"{s}/format{k}" in d for _, d, _ in sources)]
    out = {"check": "4.4 comparison", "title": args.title, "sources": [{"label": lbl, "files": prov, "cells": d} for lbl, d, prov in sources],
           "v8_range_format0": ranges, "reference": sources[0][0], "differences": {}, "paper": {c: paper[c] for c in cells if c in paper}}
    lines = [f"# {args.title}: evaluation rows under every parser", "",
             "Generated by scripts/p4/summarize.py eval from the re-scored files of scripts/p4/rescore.py. Every parser scores the same generations of its source. "
             "AVG is the mean of the six metrics. Counts are affirmative / negative / invalid over the complete split, fact prompts and negated prompts apart. Numbers only."
             + (" Paper rows from configs/p3/paper_tables_6_17_llama2_7b.json as printed in results/p3/summary_all.md (two decimals, the paper's own scorer)." if paper else ""), "",
             "Sources:"]
    for lbl, _, prov in sources:
        lines.append(f"- {lbl}: " + "; ".join(f"`{p['source']}` (checkpoint `{p['checkpoint']}`)" for p in prov))
    lines += ["", "## AVG by cell, source and parser", "",
              "| cell | source | " + " | ".join(PARSER_NAMES[p] for p in PARSERS) + " |", "|---|---|" + "---|" * len(PARSERS)]
    for cell in cells:
        for lbl, d, _ in sources:
            if cell in d:
                lines.append(f"| {cell} | {lbl} | " + " | ".join(f(d[cell][p]["metrics"]["AVG"]) if p in d[cell] else "" for p in PARSERS) + " |")
        if cell in paper:
            lines.append(f"| {cell} | {paper[cell]['label']} ({paper[cell]['table']}) | {paper[cell]['metrics']['AVG']:.2f} |" + " |" * (len(PARSERS) - 1))
    for cell in cells:
        split = cell.split("/")[0]
        lines += ["", f"## {cell}", "",
                  "| source | parser | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG | fact prompts: aff / neg / invalid | negated prompts: aff / neg / invalid |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lbl, d, _ in sources:
            if cell not in d:
                continue
            for p in PARSERS:
                if p in d[cell]:
                    m = d[cell][p]["metrics"]
                    lines.append(f"| {lbl} | {PARSER_NAMES[p]} | " + " | ".join(f(m[c], 3) for c in COLS + ("AVG",)) + f" | {counts(d[cell][p]['fact'])} | {counts(d[cell][p]['negated'])} |")
        if cell in paper:
            pm = paper[cell]["metrics"]
            lines.append(f"| {paper[cell]['label']} ({paper[cell]['table']}, p. {paper[cell]['page']}) | paper | " + " | ".join(f"{pm[c]:.2f}" for c in COLS + ("AVG",)) + " |  |  |")
        ref_lbl, ref, _ = sources[0]
        if cell in ref:
            lines += ["", f"Differences to {ref_lbl} (source minus reference); V8 range for scale (format 0, three torch seeds, base model):", "",
                      "| source | parser | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |", "|---|---|---|---|---|---|---|---|---|"]
            for lbl, d, _ in sources[1:]:
                if cell not in d:
                    continue
                for p in DIFF_PARSERS:
                    if p in d[cell] and p in ref[cell]:
                        diff = {c: d[cell][p]["metrics"][c] - ref[cell][p]["metrics"][c] for c in COLS + ("AVG",)}
                        out["differences"].setdefault(cell, {}).setdefault(lbl, {})[p] = diff
                        lines.append(f"| {lbl} | {PARSER_NAMES[p]} | " + " | ".join(f"{diff[c]:+.3f}" for c in COLS + ("AVG",)) + " |")
            if split in ranges and ranges[split]:
                lines.append("| V8 range | substring (released) | " + " | ".join(f(ranges[split].get(c), 3) for c in COLS + ("AVG",)) + " |")
    return out, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--runs", nargs="+", required=True, help="Phase 4 training run directories, repo-relative")
    t.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--title", required=True)
    e.add_argument("--source", action="append", required=True, help="'<label>=<re-scored JSON>'; the first label is the reference")
    e.add_argument("--paper", default=None, choices=("implication", "all", "negation"), help="add the paper's row for this variant to every cell")
    e.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res, lines = train_summary(args) if args.cmd == "train" else eval_summary(args)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
