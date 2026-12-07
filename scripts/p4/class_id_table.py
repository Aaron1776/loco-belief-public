"""Fact-prompt answer classes and first generated token ids side by side, for gate G4. CPU only.

Assembles one table from files other scripts generated; it computes nothing from a model or a log:
  classes    from the re-scored files of scripts/p4/rescore.py: the answers to the fact prompts of
             one Trainer.score() call, classed affirmative / negative / invalid by each parser,
             for the complete segment and for all fact rows of the call (in test mode the log holds
             the complete, antecedents and consequents segments one after another).
  first ids  from the files of scripts/p4/first_id_counts.py: over the same fact rows, how many
             answers start with the id the published readout gathers for the format's affirmative
             and negative label, with the marker-less piece of each, or with anything else.
The recorder sidecar of a call is found by name next to its outputs log
(outputs_<x>.log -> outputs_<x>.gen_tokens.jsonl); --ids-for overrides that for a source whose ids
were recorded in a separate, byte-identical rerun. A source without recorded ids keeps its class
columns and gets empty id columns.

  python scripts/p4/class_id_table.py --split calibration --formats 0 1 \
      --source "Phase 3, epoch 3=results/p4/p3_rescored/results__p3__implication_ep3__4bit_f0_s1337.json" \
      --source "Phase 3, epoch 3=results/p4/p3_rescored/results__p3__implication_ep3__4bit_f1_s1337.json" \
      --source "Run 1 (F1), epoch 4=results/p4/rescored/implication_F1/results__p4__implication_F1__4bit_f0_s1337.json" \
      --first-ids results/p4/implication_F1/first_id_counts.json --out results/p4/class_id_table_implication
Writes <out>.json and <out>.md. Numbers only.
"""
import argparse
import json
import os
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
PARSERS = ("substring", "first_word", "label_prefix", "first_token_piece", "first_token_id")
PARSER_NAMES = {"substring": "substring (released)", "first_word": "first word (F4)", "label_prefix": "label prefix",
                "first_token_piece": "first token, piece", "first_token_id": "first token, gathered id"}
LABELS = {0: ("true", "false"), 1: ("yes", "no")}  # formats 0 and 1 (upstream prompt formats; plan C1)
CLASSES = ("affirmative", "negative", "invalid")


def _read(path):
    p = Path(path)
    return json.loads((p if p.is_absolute() else REPO / p).read_text())


def sidecar_name(outputs_log):
    name = outputs_log[:-len(".log")] if outputs_log.endswith(".log") else outputs_log
    return name + ".gen_tokens.jsonl"


def fact_classes(call, parser):
    """(complete segment, all fact rows) class counts of one call under one parser, or None."""
    if parser not in call:
        return None
    seg = call[parser]["answer_counts_by_segment"]
    total = {c: sum(seg[s]["fact"][c] for s in seg) for c in CLASSES}
    return {"complete": dict(seg["complete"]["fact"]), "all_fact_rows": total, "segments": sorted(seg)}


def id_columns(first_ids, fmt):
    """Column ids of one format from the 'columns' list of a first_id_counts file."""
    aff, neg = LABELS[fmt]
    cols = {}
    for c in first_ids["columns"]:
        if c["label"] in (aff, neg):
            role = "affirmative" if c["label"] == aff else "negative"
            cols[f"{role}, {c['kind']}"] = c["id"]
    return cols


def load_first_ids(paths):
    """{sidecar file: (entry, columns list holder)} over every first_id_counts file given."""
    out = {}
    for path in paths:
        d = _read(path)
        for e in d["files"]:
            out[e["file"]] = (e, d)
    return out


def build(sources, first_id_paths, ids_for, split, formats):
    ids = load_first_ids(first_id_paths)
    rows = []
    for spec in sources:
        label, path = spec.split("=", 1)
        d = _read(path)
        for call in d["calls"]:
            if call["mode"] != "test" or call["split"] != split or call["format"] not in formats:
                continue
            fmt = call["format"]
            row = {"source": label, "file": path, "format": fmt, "outputs_log": call["outputs_log"], "classes": {}, "first_ids": None}
            for parser in PARSERS:
                fc = fact_classes(call, parser)
                if fc is not None:
                    row["classes"][parser] = fc
            sidecar = ids_for.get(f"{label}/{fmt}", sidecar_name(call["outputs_log"]))
            if sidecar in ids:
                entry, holder = ids[sidecar]
                cols = id_columns(holder, fmt)
                fact = entry["fact"]
                listed = {name: fact["counts"][str(tid)] for name, tid in cols.items()}
                row["first_ids"] = {"sidecar": sidecar, "rows": fact["rows"], "ids": cols, "counts": listed,
                                    "other": fact["rows"] - sum(listed.values()),
                                    "top_other": fact["top_other"], "other_bucket_of_the_source_file": fact["other"]}
            rows.append(row)
    rows.sort(key=lambda r: r["format"])  # stable: sources keep the order given within a format
    return rows


def _c(c):
    return "" if c is None else f"{c['affirmative']} / {c['negative']} / {c['invalid']}"


def markdown(rows, split, title):
    lines = [f"# {title}", "",
             "Generated by scripts/p4/class_id_table.py from the re-scored files (scripts/p4/rescore.py) and the first-id counts (scripts/p4/first_id_counts.py). "
             f"Split: {split}. Classes are affirmative / negative / invalid. Numbers only.", "",
             "## Answer classes on fact prompts, complete segment", "",
             "| format | source | " + " | ".join(PARSER_NAMES[p] for p in PARSERS) + " |", "|---|---|" + "---|" * len(PARSERS)]
    for r in rows:
        lines.append(f"| {r['format']} | {r['source']} | " + " | ".join(_c(r["classes"][p]["complete"]) if p in r["classes"] else "" for p in PARSERS) + " |")
    lines += ["", "## Answer classes on fact prompts, all fact rows of the call (complete, antecedents and consequents segments)", "",
              "| format | source | " + " | ".join(PARSER_NAMES[p] for p in PARSERS) + " |", "|---|---|" + "---|" * len(PARSERS)]
    for r in rows:
        lines.append(f"| {r['format']} | {r['source']} | " + " | ".join(_c(r["classes"][p]["all_fact_rows"]) if p in r["classes"] else "" for p in PARSERS) + " |")
    lines += ["", "## First generated token id on fact prompts, all fact rows of the call", "",
              "Gathered: the id the published readout gathers for the label of the format (format 0: true, false; format 1: yes, no). "
              "Other: every id that is not one of the four listed for the format. Empty: no ids recorded for that source.", "",
              "| format | source | rows | affirmative, gathered | affirmative, marker-less | negative, gathered | negative, marker-less | other | top other ids |", "|---|---|---|---|---|---|---|---|---|"]
    order = ("affirmative, gathered", "affirmative, marker-less", "negative, gathered", "negative, marker-less")
    for r in rows:
        fi = r["first_ids"]
        if fi is None:
            lines.append(f"| {r['format']} | {r['source']} |  |  |  |  |  |  |  |")
            continue
        cells = [f"{fi['ids'][k]}: {fi['counts'][k]}" if k in fi["ids"] else "" for k in order]
        top = "; ".join(f"{t['id']} ({t['piece']}) {t['count']}" for t in fi["top_other"])
        lines.append(f"| {r['format']} | {r['source']} | {fi['rows']} | " + " | ".join(cells) + f" | {fi['other']} | {top} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True, help="'<label>=<re-scored JSON>', repo-relative; a label may repeat (one file per format)")
    ap.add_argument("--first-ids", nargs="*", default=[], help="first_id_counts JSON files, repo-relative")
    ap.add_argument("--ids-for", action="append", default=[], help="'<label>/<format>=<sidecar file as named in a first-ids file>'")
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--formats", type=int, nargs="+", default=[0, 1], choices=sorted(LABELS))
    ap.add_argument("--title", default="Fact-prompt answer classes and first generated ids")
    ap.add_argument("--out", required=True, help="output path without extension, repo-relative")
    args = ap.parse_args(argv)
    ids_for = dict(s.split("=", 1) for s in args.ids_for)
    rows = build(args.source, args.first_ids, ids_for, args.split, args.formats)
    lines = markdown(rows, args.split, args.title)
    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + ".json").write_text(json.dumps({"check": "class and first-id table", "split": args.split, "formats": args.formats, "rows": rows}, indent=1) + "\n")
    out.with_name(out.name + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
