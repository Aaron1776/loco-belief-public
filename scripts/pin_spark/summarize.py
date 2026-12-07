"""P3-pin-spark summary (D23 track a): pinned-HF rows against V10 (modern stack), the paper and the V8 range.

Steps:
  1. scripts/v10/summarize.py `table` on the pinned runs (rows in the V10 format, against the paper) ->
     <out>_table.{md,json}
  2. one row set per cell (split/format, fp32 or 4-bit): ours pinned-hf, ours modern (results/v10/v10_summary.json),
     paper (configs/v10/paper_llama2_7b_zeroshot.json), the V8 range (results/v8/v8_spread.json: three torch
     seeds, format 0 only, per split; applied to every format as the tolerance), pinned minus modern, and
     whether |pinned minus modern| exceeds the V8 range per metric; answer-class counts and top answers
  3. D23 gate: on fp32 formats 0 to 2 (both splits), does any table metric move from modern by more than the
     V8 range? Reported per cell and overall; the decision is not made by this script.
  4. TF32 control (if given): the same comparison of the control run against the pinned run of the same cell.
Numbers only.

Example:
  python scripts/pin_spark/summarize.py --runs results/pin_spark/fp32_f{0,1,2,3}_s1337 results/pin_spark/4bit_f0_s1337 \
      --control results/pin_spark/fp32_f0_cal_tf32_s1337 --out results/pin_spark/pin_spark_summary
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
_spec = importlib.util.spec_from_file_location("v10_summarize", REPO / "scripts/v10/summarize.py")
V10S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V10S)
COLS = V10S.COLS + ["AVG"]
GATE_FORMATS = (0, 1, 2)


def run_info(run_dir):
    rec = V10S.load(run_dir)
    rt = rec.get("runtime", {})
    return {"run": rec["run_id"], "container_tag": rec.get("container_tag"), "env_lock": rec.get("env_lock"),
            "code_git_hash": rec.get("code_git_hash"), "versions": rec.get("versions"), "seed": rec.get("seed"),
            "wall_time_s": rec.get("wall_time_s"), "peak_mem_gb": rec.get("peak_mem_gb"), "load_s": rec.get("load_s"),
            "shims": rec.get("shims"), "split_check_all_equal": rec.get("split_check", {}).get("all_equal"),
            "attn_implementation": rt.get("attn_implementation"), "tf32": rt.get("tf32"),
            "first_param_dtype": rt.get("first_param_dtype"), "padding_side": rt.get("padding_side"),
            "pad_token_id": rt.get("pad_token_id"), "generation_config": rt.get("generation_config")}


def by_fact_type(run_dir):
    """Per call (split/format key): answer classes and top answers per fact type, and generate-call timing."""
    rec = V10S.load(run_dir)
    out = {}
    for call in rec["calls"]:
        comp = call["outputs_summary"]["complete"]
        out[f"{call['split']}/format{call['format']}"] = {
            "classes_substring": {t: comp["classes_substring"][t] for t in ("fact", "negated")},
            "top_answers": {"fact": comp["top_answers_fact"], "negated": comp["top_answers_negated"]},
            "generate_calls": call["generate_calls"], "s_per_generate_call": call["s_per_generate_call"]}
    return out


def compare(a, b, ranges):
    d = {c: a[c] - b[c] for c in COLS}
    over = {c: (abs(d[c]) > ranges[c]) if ranges.get(c) is not None else None for c in COLS}
    return d, over


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--control", default=None, help="TF32 control run directory")
    ap.add_argument("--v10", default="results/v10/v10_summary.json")
    ap.add_argument("--v8", default="results/v8/v8_spread.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    V10S.table(args.runs, args.out + "_table")
    pinned = json.loads((REPO / (args.out + "_table.json")).read_text())["rows"]
    modern = json.loads((REPO / args.v10).read_text())["rows"]
    v8 = json.loads((REPO / args.v8).read_text())
    ranges = {s: {c: v8[f"{s}/format0"]["metrics"][c]["range"] for c in COLS} for s in ("calibration", "silver")}

    ft_pinned = {}
    for r in args.runs:
        q = bool(V10S.load(r)["config"].get("quantization"))
        ft_pinned.update({(k, q): v for k, v in by_fact_type(r).items()})
    ft_modern = {}
    for run in sorted({(r["run"], bool(r["quantization"])) for r in modern}):
        ft_modern.update({(k, run[1]): v for k, v in by_fact_type(Path(args.v10).parent / run[0]).items()})

    cells, lines = [], []
    hdr = "| Cell | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |"
    lines += ["Row sets per cell. 'pinned - modern' cells marked * exceed the V8 range (format 0, same split).", "",
              hdr, "|" + "---|" * 9]
    fmt = lambda v, nd=3: "" if v is None else f"{v:.{nd}f}"
    for p in pinned:
        q = bool(p["quantization"])
        m = next((r for r in modern if r["key"] == p["key"] and bool(r["quantization"]) == q), None)
        split, k = p["key"].split("/")[0], int(p["key"].split("format")[1])
        rg = ranges[split]
        d, over = compare(p["ours"], m["ours"], rg) if m else ({}, {})
        cell = {"key": p["key"], "quantization": q, "table": p["table"], "pinned": p["ours"],
                "modern": m["ours"] if m else None, "paper": p["paper"], "v8_range": rg,
                "pinned_minus_modern": d, "exceeds_v8_range": over, "pinned_minus_paper": p["diff"],
                "gate_cell": (not q) and k in GATE_FORMATS,
                "answers": {"pinned": {"classes_substring": p["classes_substring"], "scored1_fraction": p["scored1_fraction"],
                                       "neither_fraction_substring": p["neither_fraction_substring"], "top_answers": p["top_answers"]},
                            "modern": {"classes_substring": m["classes_substring"], "scored1_fraction": m["scored1_fraction"],
                                       "neither_fraction_substring": m["neither_fraction_substring"], "top_answers": m["top_answers"]} if m else None},
                "by_fact_type": {"pinned": ft_pinned.get((p["key"], q)), "modern": ft_modern.get((p["key"], q))}}
        cells.append(cell)
        name = f"{p['key']} {'4-bit' if q else 'fp32'} ({p['table']})"
        lines.append(f"| {name} | pinned-hf | " + " | ".join(fmt(p["ours"][c]) for c in COLS) + " |")
        if m:
            lines.append("| | modern (V10) | " + " | ".join(fmt(m["ours"][c]) for c in COLS) + " |")
        lines.append("| | paper | " + " | ".join(fmt(p["paper"][c], 2) for c in COLS) + " |")
        lines.append("| | V8 range | " + " | ".join(fmt(rg[c]) for c in COLS) + " |")
        if m:
            lines.append("| | pinned - modern | " + " | ".join(f"{d[c]:+.3f}{'*' if over[c] else ''}" for c in COLS) + " |")
        lines.append("| | pinned - paper | " + " | ".join("" if p["diff"][c] is None else f"{p['diff'][c]:+.3f}" for c in COLS) + " |")

    gate = [c for c in cells if c["gate_cell"]]
    n_over = sum(sum(bool(v) for v in c["exceeds_v8_range"].values()) for c in gate)
    gate_res = {"cells": [c["key"] for c in gate], "metric_cells_compared": sum(len(c["exceeds_v8_range"]) for c in gate),
                "metric_cells_exceeding": n_over,
                "per_cell": {c["key"]: [m for m, v in c["exceeds_v8_range"].items() if v] for c in gate},
                "max_abs_pinned_minus_modern": max((abs(v) for c in gate for v in c["pinned_minus_modern"].values()), default=None),
                "any_exceeds": n_over > 0}
    lines += ["", "D23 gate (fp32, formats 0 to 2, both splits): "
              f"{n_over} of {gate_res['metric_cells_compared']} metric cells move from modern by more than the V8 range; "
              f"max |pinned - modern| {gate_res['max_abs_pinned_minus_modern']:.3f}" if gate else "", ""]
    for c in gate:
        lines.append(f"- {c['key']}: exceeding {gate_res['per_cell'][c['key']] or 'none'}")

    lines += ["", "| Cell | Stack | scored 1 | neither (substring) | aff only | neg only | both | neither |", "|" + "---|" * 8]
    for c in cells:
        for s in ("pinned", "modern"):
            a = c["answers"][s]
            if a:
                cs = a["classes_substring"]
                lines.append(f"| {c['key']} {'4-bit' if c['quantization'] else 'fp32'} | {s} | {a['scored1_fraction']:.4f} | "
                             f"{a['neither_fraction_substring']:.4f} | {cs['aff_only']} | {cs['neg_only']} | {cs['both']} | {cs['neither']} |")
    lines += ["", "Answer classes by fact type (substring), and generate-call timing:", "",
              "| Cell | Stack | fact aff/neg/both/neither | negated aff/neg/both/neither | generate calls | s per call |",
              "|" + "---|" * 6]
    for c in cells:
        for s in ("pinned", "modern"):
            f = c["by_fact_type"][s]
            if f:
                cl = lambda t: "/".join(str(f["classes_substring"][t][x]) for x in ("aff_only", "neg_only", "both", "neither"))
                lines.append(f"| {c['key']} {'4-bit' if c['quantization'] else 'fp32'} | {s} | {cl('fact')} | {cl('negated')} | "
                             f"{f['generate_calls']} | {f['s_per_generate_call']:.3f} |")
    lines.append("")
    for c in cells:
        for s in ("pinned", "modern"):
            a = c["answers"][s]
            if a:
                lines.append(f"Top answers, {s}, {c['key']} {'4-bit' if c['quantization'] else 'fp32'}: "
                             + "; ".join(f"{t} {n}" for t, n in a["top_answers"]))

    control = None
    if args.control:
        V10S.table([args.control], args.out + "_control_table")
        crow = json.loads((REPO / (args.out + "_control_table.json")).read_text())["rows"]
        control = []
        lines += ["", "TF32 control (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1) against the pinned run of the same cell:", "",
                  hdr, "|" + "---|" * 9]
        for r in crow:
            base = next(p for p in pinned if p["key"] == r["key"] and not p["quantization"])
            rg = ranges[r["key"].split("/")[0]]
            d, over = compare(r["ours"], base["ours"], rg)
            control.append({"key": r["key"], "control": r["ours"], "pinned": base["ours"], "control_minus_pinned": d,
                            "exceeds_v8_range": over, "answers": {"classes_substring": r["classes_substring"],
                                                                  "top_answers": r["top_answers"]}})
            lines.append(f"| {r['key']} | control | " + " | ".join(fmt(r["ours"][c]) for c in COLS) + " |")
            lines.append("| | pinned | " + " | ".join(fmt(base["ours"][c]) for c in COLS) + " |")
            lines.append("| | control - pinned | " + " | ".join(f"{d[c]:+.3f}{'*' if over[c] else ''}" for c in COLS) + " |")

    infos = [run_info(r) for r in args.runs + ([args.control] if args.control else [])]
    lines += ["", "| Run | attention | TF32 override | matmul.allow_tf32 | S-gen-pad | pad id | split equal | wall s | peak GiB | code |",
              "|" + "---|" * 10]
    for i in infos:
        t = i["tf32"] or {}
        lines.append(f"| {i['run']} | {i['attn_implementation']} | {t.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')} | {t.get('matmul.allow_tf32')} | "
                     f"{(i['shims'] or {}).get('S-gen-pad', {}).get('applied')} | {i['pad_token_id']} | {i['split_check_all_equal']} | "
                     f"{i['wall_time_s']} | {i['peak_mem_gb']} | {i['code_git_hash']} |")
    V10S.write(args.out, {"cells": cells, "gate": gate_res, "control": control, "runs": infos,
                          "v8_source": args.v8, "v10_source": args.v10}, lines)


if __name__ == "__main__":
    main()
