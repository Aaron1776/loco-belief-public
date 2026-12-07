"""P5b driver (D31 b, D36): probability-level readings of one checkpoint on calibration, formats 0 and 1.

Setup as the released evaluation (src/diagnostics/released_eval.run, which every Phase 4 and 5
evaluation job ran): S-wandb, torch.manual_seed(1337) and random.seed(1337), upstream QA() with the
4-bit config, the adapter of config["checkpoint"] loaded by Path B (D21) with every tensor compared
after loading (released_eval.load_checkpoint); no checkpoint for the base model (QA()'s fresh adapter,
B matrices zero). The data come from upstream Trainer.prepare_data() after random.seed(1337)
(scripts/p4/rescore.load_data) and the split is checked against data/derived/splits.json.

Prompts and rows (D36 b): the three segments Trainer.score queries in its order (complete,
antecedents, consequents; shuffle False), fact and negated prompts from
upstream preprocess_batch. Batch size: the evaluation's, as upstream Trainer computes it
(trainer.py L71: config batch_size // accumulation_steps, 64 // 16 = 4 for the 4-bit eval configs), so
batch j holds the rows of the generation run's batch j; with --gen-run it must equal that run's
recorded eval_batch_size. With --gen-run (the generation run of the same checkpoint, directory with
4bit_f<k>_s1337/), before any forward pass: every prompt must equal the outputs-log row of the same
segment and index, and the sidecar (--log-gen-tokens) must have one line per generate call with the
batch's row count; otherwise ValueError. Without --gen-run (the base model before its generation run)
the rows are built from the dataset templates and the agreement is left empty until --attach.

Per batch, one forward pass with right padding (src/p5b/prob_readout.readings): published and
renormalized readings, the two logits, P(neg), the label-pair mass and shares (V7), the argmax.
A non-finite logit at the read position stops the run. Beliefs P(true) > 0.5 (strict) under each
reading are scored by src/diagnostics/rescore.py unchanged (beliefs_from_rows with a parser that
takes the per-row class, score_beliefs under preserved_torch_rng), as Trainer.score in test mode.

Modes:
  default       the model run above; writes <out>/f<k>/records.jsonl.gz, <out>/f<k>/scores.json,
                <out>/results.json.
  --dry-run     CPU, no model: the prompt lists, the --gen-run checks and the scoring path with every
                row negative; writes <out>.json (a check record), nothing else.
  --attach      CPU, no model: for a run made without --gen-run, checks its records against
                --gen-run and fills the first generated ids and the agreement counts.
  --layout-check  (D36 f) the model run with, per batch, a second forward pass in the generate
                layout (left padding, position_ids from the mask); writes <out>/layout_check.json with
                the largest absolute logit difference at the read position, the argmax agreement
                between layouts and the scores of both layouts; no records.
Run through scripts/upstream_env.sh (D12), for example
  scripts/upstream_env.sh python /workspace/scripts/p5b/run_prob_eval.py --tag implication_ren_LS_1337 \
      --config configs/p5/eval_llama2_7b_implication_ren_LS_1337_ep4_4bit.json \
      --gen-run results/p5/implication_ren_LS_1337 --out-dir results/p5b/implication_ren_LS_1337
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.diagnostics import eval_outputs as EO  # noqa: E402
from src.diagnostics import rescore as RS  # noqa: E402
from src.p4 import gen_tokens as GT  # noqa: E402
from src.p5b import prob_readout as PR  # noqa: E402

SPLIT = "calibration"
READINGS = {"published": "pub_aff", "renormalized": "ren_aff"}
KINDS = ("fact", "negated")


def _rescore_module():
    spec = importlib.util.spec_from_file_location("p4_rescore", REPO / "scripts/p4/rescore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---- prompts and the generation run's files -----------------------------------------------------

def prompt_lists(data, k):
    """[(segment, [(fact prompts, negated prompts) per batch], samples)] in Trainer.score order."""
    from models.loco.prompts import preprocess_batch

    out = []
    with RS.preserved_torch_rng():  # iterating a DataLoader draws from the torch CPU generator (D27 i)
        for name, loader in RS.segment_loaders(data, "test", SPLIT):
            batches = [(list(preprocess_batch(batch=b["fact"], prompt_format=k)),
                        list(preprocess_batch(batch=b["negated_fact"], prompt_format=k))) for b in loader]
            out.append((name, batches, RS.samples_of(loader)))
    return out


def eval_batch_size(config):
    """upstream Trainer.batch_size (trainer.py L71) for a non-macaw config."""
    return config["batch_size"] // config["accumulation_steps"]


def gen_paths(gen_run, k):
    d = REPO / gen_run / f"4bit_f{k}_s1337"
    log = d / f"outputs_{SPLIT}_f{k}.log"
    side = GT.resolve(GT.sidecar_path(log))
    if side is None:
        raise FileNotFoundError(f"no sidecar for {log}")
    return RS.resolve_log(log), side


def sidecar_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["new_ids"] for line in f if line.strip()]


def check_against_gen(lists, log_path, side_path):
    """Compare the prompt lists with the generation run's outputs log and sidecar. Raises ValueError
    on any difference. Returns (log rows by segment, first ids by segment {"fact": [...], "negated": [...]},
    a report dict)."""
    sizes = [(name, len(samples)) for name, _, samples in lists]
    rows = EO.segment(RS.read_rows(log_path), sizes)  # raises if the row count differs
    n_checked = 0
    for name, batches, _ in lists:
        flat_f = [p for f, _ in batches for p in f]
        flat_n = [p for _, n in batches for p in n]
        for i, (r, pf, pn) in enumerate(zip(rows[name], flat_f, flat_n)):
            if r["prompt"] != pf or r["neg_prompt"] != pn:
                raise ValueError(f"prompt order: {name} row {i} differs from the generation run's log: {r['prompt']!r} vs {pf!r}")
            n_checked += 1
    lines = sidecar_lines(side_path)
    expected = [len(x) for _, batches, _ in lists for f, n in batches for x in (f, n)]
    if len(lines) != len(expected):
        raise ValueError(f"sidecar: {len(lines)} lines for {len(expected)} generate calls")
    for j, (line, n) in enumerate(zip(lines, expected)):
        if len(line) != n:
            raise ValueError(f"sidecar line {j}: {len(line)} rows, the batch has {n}")
    fact_ids, neg_ids = GT.read(side_path)
    fact_seg, neg_seg = EO.segment(fact_ids, sizes), EO.segment(neg_ids, sizes)
    first = {name: {"fact": [GT.first_id(x) for x in fact_seg[name]], "negated": [GT.first_id(x) for x in neg_seg[name]]}
             for name, _ in sizes}
    report = {"outputs_log": str(Path(log_path).relative_to(REPO)), "sidecar": str(Path(side_path).relative_to(REPO)),
              "rows_checked": n_checked, "sidecar_lines": len(lines), "prompts_equal": True, "sidecar_rows_equal": True}
    return rows, first, report


def template_rows(lists, k):
    from models.loco.prompts import FORMATS

    t = FORMATS[k]["prompt"]
    return {name: [{"prompt": t.format(fact=s["fact"]), "answer": None, "neg_prompt": t.format(fact=s["negated_fact"]),
                    "neg_answer": None} for s in samples] for name, _, samples in lists}


# ---- scoring -----------------------------------------------------------------------------------

def score_classes(data, k, lists, rows_by_seg, classes_by_seg):
    """The released scores of per-row classes through the unchanged re-scoring path.
    classes_by_seg[name] = (fact classes, negated classes)."""
    from models.loco.prompts import FORMATS

    with RS.preserved_torch_rng():
        segments, counts = {}, {}
        for name, _, samples in lists:
            segments[name], counts[name] = RS.beliefs_from_rows(rows_by_seg[name], samples, FORMATS[k], PR.class_parser,
                                                                 classes_by_seg[name])
        scores = RS.score_beliefs(segments, data["constraints"]["test"], "test", SPLIT, k)
    blk = RS.block(scores, "test", SPLIT, k)
    blk["scores"] = scores
    blk["belief_counts_by_segment"] = {name: {who: {"true": c[who]["affirmative"], "false": c[who]["negative"]}
                                              for who in ("fact", "negated")} for name, c in counts.items()}
    tot = {who: {"true": 0, "false": 0} for who in ("fact", "negated")}
    for c in blk["belief_counts_by_segment"].values():
        for who in tot:
            for v in tot[who]:
                tot[who][v] += c[who][v]
    blk["belief_counts_all_segments"] = tot
    return blk


def classes_of(recs_by_seg, key):
    return {name: ([PR.belief_class(r[key]) for r in recs["fact"]], [PR.belief_class(r[key]) for r in recs["negated"]])
            for name, recs in recs_by_seg.items()}


# ---- statistics from the per-prompt records ----------------------------------------------------

def agreement(recs_by_seg):
    out, tot = {}, {who: {"n": 0, "with_first_id": 0, "equal": 0} for who in KINDS}
    for name, recs in recs_by_seg.items():
        out[name] = {}
        for who in KINDS:
            rs = recs[who]
            have = [r for r in rs if r.get("first_gen_id") is not None]
            eq = sum(1 for r in have if r["first_gen_id"] == r["argmax_id"])
            out[name][who] = {"n": len(rs), "with_first_id": len(have), "equal": eq}
            for f, v in (("n", len(rs)), ("with_first_id", len(have)), ("equal", eq)):
                tot[who][f] += v
    return {"by_segment": out, "all_segments": tot}


def stats(recs_by_seg):
    c = recs_by_seg["complete"]
    med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    out = {"segment": "complete"}
    for who in KINDS:
        rs = c[who]
        out[who] = {"median_pub_aff": med([r["pub_aff"] for r in rs]), "median_ren_aff": med([r["ren_aff"] for r in rs]),
                    "median_pair_mass": med([r["pair_mass"] for r in rs]),
                    "mean_pair_mass": sum(r["pair_mass"] for r in rs) / len(rs) if rs else None, "n": len(rs)}
    both = c["fact"] + c["negated"]
    out["fact_and_negated"] = {"median_pair_mass": med([r["pair_mass"] for r in both]),
                               "mean_pair_mass": sum(r["pair_mass"] for r in both) / len(both), "n": len(both)}
    top = Counter((r["argmax_id"], r["argmax_piece"]) for r in c["fact"]).most_common(5)
    out["top_argmax_fact"] = [{"id": i, "piece": p, "count": n} for (i, p), n in top]
    return out


# ---- model --------------------------------------------------------------------------------------

def load_model(config):
    from src.diagnostics import released_eval as RE

    _, stub = RE.import_upstream_run()
    import torch
    from models.loco.model import QA
    from models.loco.trainer import DEFAULT_CONFIG

    torch.manual_seed(C.SEED)
    random.seed(C.SEED)
    torch.cuda.reset_peak_memory_stats()
    qa = QA(quantization=config["quantization"], model_hf_name=config["model"],
            factuality=config.get("factuality", DEFAULT_CONFIG["factuality"]),
            use_table_truth=config.get("use_table_truth", DEFAULT_CONFIG["use_table_truth"]), gpu_id=0)
    ckpt = None
    if "checkpoint" in config:
        ckpt = RE.load_checkpoint(qa, config["checkpoint"], "peft-state-dict", config["quantization"])
    qa.to(0)
    return qa, ckpt, stub, RE.runtime_settings(qa)


def forward_format(qa, data, k, lists, first_by_seg, layout_check):
    import torch
    from models.loco.prompts import FORMATS

    aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
    tok, model = qa.tokenizer, qa.model
    if tok.padding_side != "right":
        raise SystemExit(f"[p5b] tokenizer padding side is {tok.padding_side!r}, expected right (D36 c)")
    model.eval()
    recs = {}
    left = {} if layout_check else None
    lc = {"max_abs_logit_diff": 0.0, "argmax_equal": {who: 0 for who in KINDS}, "n": {who: 0 for who in KINDS}} if layout_check else None
    ids = None
    with torch.no_grad():
        for name, batches, _ in lists:
            recs[name] = {who: [] for who in KINDS}
            if layout_check:
                left[name] = {who: [] for who in KINDS}
            row = 0
            for f, n in batches:
                for who, prompts in (("fact", f), ("negated", n)):
                    r = PR.readings(model, tok, prompts, aff, neg, 0, keep_logits=layout_check)
                    if not r["finite"]:
                        raise SystemExit(f"[p5b] non-finite logit at the read position: format {k} {name} {who} batch starting at row {row}")
                    ids = r["ids"]
                    pieces = tok.convert_ids_to_tokens(r["argmax"].tolist())
                    for i, v in enumerate(PR.rows_from_readings(r, prompts)):
                        v.update({"segment": name, "row": row + i, "kind": who, "prompt_sha256": sha(prompts[i]),
                                  "id_aff": ids[0], "id_neg": ids[1], "argmax_piece": pieces[i]})
                        fid = None if first_by_seg is None else first_by_seg[name][who][row + i]
                        v["first_gen_id"] = fid
                        v["argmax_eq_first"] = None if fid is None else (fid == v["argmax_id"])
                        recs[name][who].append(v)
                    if layout_check:
                        rl = PR.readings(model, tok, prompts, aff, neg, 0, layout="left_mask_positions", keep_logits=True)
                        if not rl["finite"]:
                            raise SystemExit(f"[p5b] non-finite logit in the generate layout: format {k} {name} {who}")
                        lc["max_abs_logit_diff"] = max(lc["max_abs_logit_diff"], float((r["at"] - rl["at"]).abs().max()))
                        lc["argmax_equal"][who] += int((r["argmax"] == rl["argmax"]).sum())
                        lc["n"][who] += len(prompts)
                        left[name][who].extend(PR.rows_from_readings(rl, prompts))
                row += len(f)
    return recs, ids, left, lc


# ---- outputs ------------------------------------------------------------------------------------

def write_records(path, recs_by_seg):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for name, recs in recs_by_seg.items():
            for who in KINDS:
                for r in recs[who]:
                    fh.write(json.dumps(r) + "\n")


def read_records(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out.setdefault(r["segment"], {who: [] for who in KINDS})[r["kind"]].append(r)
    return out


def format_scores(data, k, lists, rows_by_seg, recs, ids, gen_report):
    sc = {"format": k, "split": SPLIT, "labels_gathered_ids": ids, "segment_sizes": {n: len(s) for n, _, s in lists},
          "gen_run_checks": gen_report, "readings": {}}
    for reading, key in READINGS.items():
        sc["readings"][reading] = score_classes(data, k, lists, rows_by_seg, classes_of(recs, key))
    sc["agreement"] = agreement(recs)
    sc["stats"] = stats(recs)
    return sc


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", required=True, help="4-bit eval config; its checkpoint key is the adapter (none for the base model)")
    ap.add_argument("--gen-run", default=None, help="generation run directory of the same checkpoint (repo-relative)")
    ap.add_argument("--train-results", default=None, help="results.json of the training run (provenance only)")
    ap.add_argument("--formats", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out-dir", required=True, help="output directory (repo-relative); with --dry-run the check record path without .json")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--attach", action="store_true")
    mode.add_argument("--layout-check", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    timer = C.Timer()
    C.ensure_paths()
    cfg_path = REPO / args.config
    config = json.loads(cfg_path.read_text())
    out = REPO / args.out_dir
    eval_bs = eval_batch_size(config)
    if args.gen_run:
        for k in args.formats:
            rec_bs = json.loads((REPO / args.gen_run / f"4bit_f{k}_s1337" / "scores.json").read_text())["eval_batch_size"]
            if rec_bs != eval_bs:
                raise SystemExit(f"[p5b] batch size {eval_bs} differs from the generation run's eval_batch_size {rec_bs}")
    # random.seed(1337), prepare_data with the evaluation's batch size, split check (raises if not equal)
    data, split = _rescore_module().load_data(batch_size=eval_bs)
    if not split["all_equal"]:
        raise SystemExit("[p5b] split check False")
    lists = {k: prompt_lists(data, k) for k in args.formats}
    gen = {}
    if args.gen_run:
        for k in args.formats:
            gen[k] = check_against_gen(lists[k], *gen_paths(args.gen_run, k))
            print(f"[p5b] format {k}: {gen[k][2]['rows_checked']} rows equal to {gen[k][2]['outputs_log']}; "
                  f"{gen[k][2]['sidecar_lines']} sidecar lines", flush=True)

    if args.dry_run:
        rec = {"check": "5b.1-dry-run", "tag": args.tag, "config": args.config, "gen_run": args.gen_run, "split_check": split, "batch_size": eval_bs,
               "code_git_hash": C.git_hash(), "formats": {}}
        for k in args.formats:
            rows = gen[k][0] if k in gen else template_rows(lists[k], k)
            neg = {name: (["negative"] * len(s), ["negative"] * len(s)) for name, _, s in lists[k]}
            blk = score_classes(data, k, lists[k], rows, neg)
            rec["formats"][str(k)] = {"segment_sizes": {n: len(s) for n, _, s in lists[k]},
                                      "batches": {n: len(b) for n, b, _ in lists[k]},
                                      "gen_run_checks": gen[k][2] if k in gen else None,
                                      "template_rows": k not in gen,
                                      "scoring_path_all_negative_avg6": blk["avg6_recomputed"]}
        rec["wall_time_s"] = timer.s()
        C.write_json(out.with_suffix(".json"), rec)
        print(f"[p5b] dry run {args.tag}: ok, wrote {out}.json")
        return

    if args.attach:
        if not args.gen_run:
            raise SystemExit("[p5b] --attach needs --gen-run")
        for k in args.formats:
            d = out / f"f{k}"
            recs = read_records(d / "records.jsonl.gz")
            rows, first, report = gen[k]
            for name, batches, _ in lists[k]:
                for pos, who in enumerate(KINDS):
                    plist = [p for pair in batches for p in pair[pos]]
                    if len(plist) != len(recs[name][who]):
                        raise ValueError(f"attach: {len(recs[name][who])} records for {len(plist)} prompts in {name} {who}")
                    for i, r in enumerate(recs[name][who]):
                        if r["prompt_sha256"] != sha(plist[i]):
                            raise ValueError(f"attach: record {name} {who} {i} is not the prompt of the generation run")
                        fid = first[name][who][i]
                        r["first_gen_id"] = fid
                        r["argmax_eq_first"] = None if fid is None else (fid == r["argmax_id"])
            write_records(d / "records.jsonl.gz", recs)
            sc = json.loads((d / "scores.json").read_text())
            sc["agreement"] = agreement(recs)
            sc["gen_run_checks"] = report
            ids = sc["labels_gathered_ids"]
            # the scores with the generation run's logged rows in place of the template rows (same classes)
            for reading, key in READINGS.items():
                sc["readings"][reading] = score_classes(data, k, lists[k], rows, classes_of(recs, key))
            sc["labels_gathered_ids"] = ids
            C.write_json(d / "scores.json", sc)
        res = json.loads((out / "results.json").read_text())
        res["attach"] = {"gen_run": args.gen_run, "code_git_hash": C.git_hash(), "wall_time_s": timer.s()}
        C.write_json(out / "results.json", res)
        print(f"[p5b] attached {args.gen_run} to {args.out_dir}")
        return

    qa, ckpt, stub, settings = load_model(config)
    load_s = timer.s()
    print(f"[p5b] {args.tag}: model loaded in {load_s} s; checkpoint {json.dumps(ckpt)[:300] if ckpt else 'none (base model)'}", flush=True)
    res = C.base_record("5b.2" if not args.layout_check else "5b.2-layout-check", args.tag)
    res.update({"phase": "5b", "tag": args.tag, "config_path": args.config, "config": config, "checkpoint": ckpt,
                "gen_run": args.gen_run, "seed": {"torch": C.SEED, "python": C.SEED}, "split_check": split,
                "shims": {"S-wandb": stub}, "runtime": settings, "load_s": load_s, "layout": "right (D36 c)",
                "padding_side": qa.tokenizer.padding_side, "batch_size": eval_bs, "formats": {}})
    if args.train_results:
        from src.diagnostics.released_eval import training_provenance

        res["checkpoint_training"] = training_provenance(args.train_results)
    layout = {}
    for k in args.formats:
        t0 = C.Timer()
        first = gen[k][1] if k in gen else None
        recs, ids, left, lc = forward_format(qa, data, k, lists[k], first, args.layout_check)
        fwd_s = t0.s()
        rows = gen[k][0] if k in gen else template_rows(lists[k], k)
        sc = format_scores(data, k, lists[k], rows, recs, ids, gen[k][2] if k in gen else None)
        if args.layout_check:
            lc["right"] = {reading: sc["readings"][reading]["avg6_recomputed"] for reading in READINGS}
            lc["left_mask_positions"] = {reading: score_classes(data, k, lists[k], rows, classes_of(left, key))["avg6_recomputed"]
                                         for reading, key in READINGS.items()}
            lc["forward_s"] = fwd_s
            layout[str(k)] = lc
        else:
            write_records(out / f"f{k}" / "records.jsonl.gz", recs)
            sc["forward_s"] = fwd_s
            C.write_json(out / f"f{k}" / "scores.json", sc)
        res["formats"][str(k)] = {"forward_s": fwd_s, "n_prompts": sum(len(r[w]) for r in recs.values() for w in KINDS),
                                  "avg6": {reading: sc["readings"][reading]["avg6_recomputed"] for reading in READINGS}}
        print(f"[p5b] {args.tag} format {k}: forward {fwd_s} s; AVG published {res['formats'][str(k)]['avg6']['published']:.4f}, "
              f"renormalized {res['formats'][str(k)]['avg6']['renormalized']:.4f}", flush=True)
    res["wall_time_s"] = timer.s()
    res["peak_mem_gb"] = C.peak_mem_gb()
    if args.layout_check:
        C.write_json(out / "layout_check.json", {"tag": args.tag, "formats": layout, "code_git_hash": C.git_hash()})
    C.write_json(out / "results.json", res)
    print(f"[p5b] {args.tag}: done, wall {res['wall_time_s']} s, peak {res['peak_mem_gb']} GiB", flush=True)


if __name__ == "__main__":
    main()
