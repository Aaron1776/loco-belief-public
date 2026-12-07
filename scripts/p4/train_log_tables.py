"""Tables from the per-batch training logs (train_log.jsonl of src/p3/train_released.py). CPU only.

  rise     For each run directory: the first batch of the last epoch whose loss exceeds the maximum
           of the epoch before it, the losses of the 10 batches before and after it (continuing
           into the previous epoch's last batches when needed), and the prompt format drawn for
           each of those batches. Numbers only.
           The format comes from the log when the run recorded it (--observe-e1). Phase 3 logs did
           not, so the draws are replayed: random.seed(1337), upstream Trainer.prepare_data()
           (unmodified, on a stand-in object), then for every epoch the run's number of
           random.choice([0, 1]) draws. The replay is accepted only if the Python random state at
           the start of every epoch has the sha256 the run recorded and the per-epoch draw counts
           equal the recorded ones; otherwise the format column is left empty and the reason given.
           The replay needs the upstream package and data: run it through scripts/upstream_env.sh.
  compare  Two runs with the same seeds: the first batch where the per-batch losses differ, the
           largest absolute difference before it, and, from the log that has it, the number of
           E1-pattern samples in that batch and in every batch before it.

  scripts/upstream_env.sh python /workspace/scripts/p4/train_log_tables.py rise \
      --runs results/p3/3_implication_published_f01_1337 results/p3/3_all_published_f01_1337 --out results/p4/checks/loss_rise_p3
  python scripts/p4/train_log_tables.py compare --a results/p3/3_implication_published_f01_1337 \
      --b results/p4/4_implication_published_f01_1337_F1 --out results/p4/checks/f1_vs_p3_train_log
"""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

WINDOW = 10


def read_log(run_dir):
    rows = [json.loads(line) for line in (REPO / run_dir / "train_log.jsonl").read_text().splitlines() if line.strip()]
    by_epoch = {}
    for r in rows:
        by_epoch.setdefault(r["epoch"], []).append(r)
    for e, rs in by_epoch.items():
        assert [r["batch"] for r in rs] == list(range(len(rs))), f"{run_dir}: epoch {e} batches are not 0..n-1"
    return by_epoch


def py_random_sha():
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()


def replay_formats(rec):
    """Format draws of every epoch, replayed and checked against the run's recorded random states.
    Returns ({epoch: [format per batch]}, report)."""
    from src.diagnostics import common as C

    C.ensure_paths()
    from models.loco.trainer import Trainer

    report = {"method": "replay", "seed": rec["seed"]["python"], "epochs": {}}
    random.seed(rec["seed"]["python"])
    report["state_after_seed_equals_recorded_after_setup"] = py_random_sha() == rec["runtime"]["py_random_state_sha256_after_setup"]
    stand_in = SimpleNamespace(model_net=SimpleNamespace(get_model_type=lambda: "decoder"), batch_size=rec["loader_batch_size"], run_parallel=False)
    Trainer.prepare_data(stand_in)
    formats, ok = {}, report["state_after_seed_equals_recorded_after_setup"]
    for entry in rec["epochs"]:
        e = entry["epoch"]
        state_ok = py_random_sha() == entry["py_random_state_sha256_at_start"]
        draws = [random.choice([0, 1]) for _ in range(entry["n_batches"])]
        counts = {"0": draws.count(0), "1": draws.count(1)}
        counts_ok = counts == entry["format_draws"]
        report["epochs"][str(e)] = {"state_at_start_equals_recorded": state_ok, "draw_counts": counts, "draw_counts_equal_recorded": counts_ok}
        ok = ok and state_ok and counts_ok
        formats[e] = draws
    report["verified"] = ok
    return (formats if ok else None), report


def formats_of(run_dir, by_epoch, rec):
    if all("format" in r and r["format"] is not None for rs in by_epoch.values() for r in rs):
        return {e: [r["format"] for r in rs] for e, rs in by_epoch.items()}, {"method": "logged per batch (--observe-e1)", "verified": True}
    try:
        return replay_formats(rec)
    except Exception as e:  # noqa: BLE001
        return None, {"method": "replay", "verified": False, "error": f"{type(e).__name__}: {e}"}


def rise(run_dir):
    by_epoch = read_log(run_dir)
    rec = json.loads((REPO / run_dir / "results.json").read_text())
    last = max(by_epoch)
    prev_max = max(r["loss"] for r in by_epoch[last - 1])
    prev_argmax = max(by_epoch[last - 1], key=lambda r: r["loss"])["batch"]
    losses = [r["loss"] for r in by_epoch[last]]
    first = next((i for i, x in enumerate(losses) if x > prev_max), None)
    formats, fmt_report = formats_of(run_dir, by_epoch, rec)
    out = {"run": run_dir, "run_id": rec.get("run_id"), "variant": rec.get("variant"), "fixes": rec.get("fixes"),
           "last_epoch": last, "n_batches": len(losses), "previous_epoch_max_loss": prev_max, "previous_epoch_max_batch": prev_argmax,
           "first_batch_above_previous_max": first, "formats": fmt_report, "window": []}
    if first is not None:
        # the window runs over the two epochs joined, so it can start in the previous epoch's tail
        joined = [(last - 1, r) for r in by_epoch[last - 1]] + [(last, r) for r in by_epoch[last]]
        center = len(by_epoch[last - 1]) + first
        for j in range(max(0, center - WINDOW), min(len(joined), center + WINDOW + 1)):
            e, r = joined[j]
            row = {"epoch": e, "batch": r["batch"], "offset": j - center, "loss": r["loss"],
                   "format": None if formats is None else formats[e][r["batch"]]}
            if "n_e1" in r:
                row["n_e1"] = r["n_e1"]
            out["window"].append(row)
        out["n_batches_above_previous_max"] = sum(x > prev_max for x in losses)
        out["batches_above_previous_max_by_format"] = None if formats is None else {
            str(f): sum(1 for i, x in enumerate(losses) if x > prev_max and formats[last][i] == f) for f in (0, 1)}
    return out


def rise_markdown(results):
    lines = ["# Loss rise in the last epoch: per-batch losses around the first batch above the previous epoch's maximum", "",
             "Generated by scripts/p4/train_log_tables.py rise from train_log.jsonl and results.json. Numbers only.", ""]
    for r in results:
        lines += [f"## {r['run_id']} (variant {r['variant']}, fixes {r['fixes']})", "",
                  f"- epoch {r['last_epoch'] - 1} maximum per-batch loss: {r['previous_epoch_max_loss']:.4f} (batch {r['previous_epoch_max_batch']})",
                  f"- first batch of epoch {r['last_epoch']} above it: {r['first_batch_above_previous_max']} of {r['n_batches']}",
                  f"- batches of epoch {r['last_epoch']} above it: {r.get('n_batches_above_previous_max')}; by format: {r.get('batches_above_previous_max_by_format')}",
                  f"- format column: {r['formats']['method']}; verified: {r['formats']['verified']}", ""]
        if r["window"]:
            has_e1 = any("n_e1" in w for w in r["window"])
            lines += ["| epoch | batch | offset | loss | format |" + (" E1-pattern samples |" if has_e1 else ""), "|---|---|---|---|---|" + ("---|" if has_e1 else "")]
            for w in r["window"]:
                fmt = "" if w["format"] is None else str(w["format"])
                lines.append(f"| {w['epoch']} | {w['batch']} | {w['offset']:+d} | {w['loss']:.4f} | {fmt} |" + (f" {w.get('n_e1', '')} |" if has_e1 else ""))
            lines.append("")
    return lines


def compare(a_dir, b_dir):
    a, b = read_log(a_dir), read_log(b_dir)
    rows_a = [r for e in sorted(a) for r in a[e]]
    rows_b = [r for e in sorted(b) for r in b[e]]
    n = min(len(rows_a), len(rows_b))
    assert all((rows_a[i]["epoch"], rows_a[i]["batch"]) == (rows_b[i]["epoch"], rows_b[i]["batch"]) for i in range(n))
    diffs = [abs(rows_a[i]["loss"] - rows_b[i]["loss"]) for i in range(n)]
    first = next((i for i, d in enumerate(diffs) if d != 0.0), None)
    # E1-pattern counts per batch from whichever log recorded them (the batch order is the same in
    # both runs as long as they share the seeds: it comes from the torch generator, not from the loss)
    source = "b" if any("n_e1" in r for r in rows_b) else ("a" if any("n_e1" in r for r in rows_a) else None)
    e1 = None if source is None else [r.get("n_e1") for r in (rows_b if source == "b" else rows_a)][:n]
    first_e1 = None if e1 is None else next((i for i, k in enumerate(e1) if k), None)

    def where(i):
        return None if i is None else {"global_batch": i, "epoch": rows_a[i]["epoch"], "batch": rows_a[i]["batch"],
                                       "loss_a": rows_a[i]["loss"], "loss_b": rows_b[i]["loss"], "abs_diff": diffs[i],
                                       "n_e1_in_batch": None if e1 is None else e1[i]}

    out = {"a": a_dir, "b": b_dir, "n_batches_a": len(rows_a), "n_batches_b": len(rows_b), "n_compared": n,
           "n_identical_losses": sum(d == 0.0 for d in diffs), "max_abs_diff": max(diffs) if diffs else None,
           "first_batch_with_a_nonzero_difference": where(first),
           "e1_counts_from": source, "n_batches_with_an_e1_sample": None if e1 is None else sum(1 for k in e1 if k),
           "n_e1_samples": None if e1 is None else sum(k or 0 for k in e1),
           "first_batch_with_an_e1_sample": where(first_e1)}
    if first_e1 is not None:
        before = diffs[:first_e1]
        out["before_first_e1_batch"] = {"n": len(before), "n_identical_losses": sum(d == 0.0 for d in before),
                                        "max_abs_diff": max(before) if before else 0.0}
    if first is not None:
        before = diffs[:first]
        out["before_first_difference"] = {"n": len(before), "max_abs_diff": max(before) if before else 0.0}
        out["first_difference_is_at_or_after_first_e1_batch"] = None if first_e1 is None else first >= first_e1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rise")
    r.add_argument("--runs", nargs="+", required=True, help="training run directories, repo-relative")
    r.add_argument("--out", required=True, help="output path without extension, repo-relative (.json and .md are written)")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.cmd == "rise":
        results = [rise(d) for d in args.runs]
        out.with_suffix(".json").write_text(json.dumps({"check": "loss rise", "window": WINDOW, "runs": results}, indent=1) + "\n")
        out.with_suffix(".md").write_text("\n".join(rise_markdown(results)) + "\n")
        print("\n".join(rise_markdown(results)))
    else:
        res = compare(args.a, args.b)
        out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
