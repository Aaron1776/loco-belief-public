"""Phase 6.6 driver (D37): one checkpoint on the Mondo statements, formats 0 and 1.

Setup as the released evaluation (src/diagnostics/released_eval): S-wandb, torch.manual_seed(1337) and
random.seed(1337) before QA() with the 4-bit config; the corrected condition installs fixes F3, F4 and
F7 (src/fixes), the released condition the shim S-gen-pad only (right padding during generate); the
adapter of config["checkpoint"] is loaded by Path B (D21) with every tensor compared after loading (none
for the base model); the recorder (src/p4/gen_tokens) logs the generated token ids of every row.

Before the model is loaded: the data checks of src/p6eval/onto_eval.check_data (sha256 of the statement
table and the chain file, chain statement ids, the all-true set of 831 chains and 2,633 statements).

Per format k (D37 b, c, e):
  generation  torch.manual_seed(<eval seed>) reset, the CUDA generator's sha256 recorded; the statements in
              table order, batches of the evaluation's size (config batch_size // accumulation_steps,
              upstream Trainer), each batch through upstream QA.infer_fact and postprocess_answers. Then:
              4,647 output rows, row i the prompt of statement i; the sidecar of one line per batch with the
              batch's row count; the substring class of every row equal to upstream's label; each check
              raises. Classes under the five generation parsers (Phase 4).
  readings    (corrected condition, not with --generation-only) src/p5b/prob_readout.readings on the same
              batches, right padding: published and renormalized P(true) > 0.5, and the argmax first token
              (the argmax id classed by the first_token_piece rule). A non-finite logit stops the run.
  metrics     per answer source, src/p6eval/onto_eval.metric_block (D34 metrics unchanged, the pooled cell
              of D37 h); argmax agreement with the first generated id.
Outputs under --out-dir: gen_f<k>/outputs.log and outputs.gen_tokens.jsonl, gen_f<k>/answers.tsv,
prob_f<k>/records.jsonl.gz, metrics_f<k>.json, results.json. With --dry-run (CPU, no model): the data
checks, the prompt lists, the configuration and adapter files, the tokenizer's label ids and parsers,
and the metric assembly on an all-negative answer vector; writes <out-dir>.json only.
Run through scripts/upstream_env.sh (D12), for example
  scripts/upstream_env.sh python /workspace/scripts/p6/run_onto_eval.py --tag base_4bit \
      --config configs/p5b/eval_llama2_7b_base_4bit.json --condition corrected --out-dir results/p6/eval/base_4bit
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.p6eval import onto_eval as O  # noqa: E402

CORRECTED_FIXES = ["F3", "F4", "F7"]
V5_IDS = {0: (1565, 2089), 1: (4874, 694)}


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def eval_batch_size(config):
    """upstream Trainer.batch_size (trainer.py L71) for a non-macaw config."""
    return config["batch_size"] // config["accumulation_steps"]


def write_answers(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["statement_id", "prompt_sha256", "answer", "upstream_label", "first_id"] + list(O.GEN_SOURCES)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r["statement_id"], sha(r["prompt"]), json.dumps(r["answer"]), r["upstream_label"], r["first_id"]]
                       + [r["classes"][s] for s in O.GEN_SOURCES])


def gzip_if_large(path, limit=500_000):
    path = Path(path)
    if path.exists() and path.stat().st_size > limit:
        with open(path, "rb") as fi, gzip.open(str(path) + ".gz", "wb") as fo:
            fo.write(fi.read())
        path.unlink()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", required=True, help="4-bit eval config; its checkpoint key is the adapter (none for the base model)")
    ap.add_argument("--condition", choices=["corrected", "released"], required=True)
    ap.add_argument("--eval-seed", type=int, default=C.SEED, help="torch seed reset before each format's generation pass")
    ap.add_argument("--generation-only", action="store_true", help="no readings (released jobs and the sampling-range repeats)")
    ap.add_argument("--formats", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--train-results", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def dry_run(args, config, statements, chains, data_rep, out, timer):
    from src.diagnostics import rescore as RS
    from src.p5 import readout as RD

    rec = {"check": "6.6.1-dry-run", "tag": args.tag, "config": args.config, "condition": args.condition, "eval_seed": args.eval_seed,
           "generation_only": args.generation_only, "data": data_rep, "batch_size": eval_batch_size(config), "code_git_hash": C.git_hash()}
    ck = config.get("checkpoint")
    if ck:
        d = REPO / ck
        files = {f: (d / f).exists() for f in ("adapter_config.json", "adapter_model.safetensors")}
        if not all(files.values()):
            raise SystemExit(f"[6.6] checkpoint files missing in {ck}: {files}")
        acfg = json.loads((d / "adapter_config.json").read_text())
        rec["checkpoint"] = {"path": ck, "files": files, "r": acfg.get("r"), "lora_alpha": acfg.get("lora_alpha"),
                             "target_modules": sorted(acfg.get("target_modules") or [])}
    if args.train_results and not (REPO / args.train_results).exists():
        raise SystemExit(f"[6.6] missing {args.train_results}")
    tok = C.load_tokenizer()
    parsers = RS.default_parsers(tok, with_ids=True)
    piece = parsers["first_token_piece"]
    rec["formats"] = {}
    for k in args.formats:
        aff, neg = O.labels(k)
        ids = RD.first_label_ids(tok, [aff, neg], "cpu").tolist()
        if tuple(ids) != V5_IDS[k]:
            raise SystemExit(f"[6.6] label ids {ids} differ from V5 {V5_IDS[k]} in format {k}")
        ps = O.prompts(statements, k)
        neg_ans = {s["statement_id"]: "negative" for s in statements}
        blk = O.metric_block(statements, chains, neg_ans)
        rec["formats"][str(k)] = {"prompts": len(ps), "batches": len(O.batches(len(ps), eval_batch_size(config))),
                                  "first_prompt_sha256": sha(ps[0]), "label_ids": ids,
                                  "argmax_piece_of_label_ids": [piece([i], aff, neg) for i in ids],
                                  "all_negative_statement_accuracy": blk["statement_accuracy"]["accuracy"],
                                  "all_negative_pooled_balanced": blk["pooled"]["balanced"]["consistency"]}
    rec["wall_time_s"] = timer.s()
    C.write_json(out.with_suffix(".json"), rec)
    print(f"[6.6] dry run {args.tag}: ok, wrote {out}.json")


def load_model(config, condition):
    from src.diagnostics import released_eval as RE
    from src import fixes as FX
    from src.p4 import gen_tokens as GT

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
    info = {"S-wandb": stub}
    if condition == "corrected":
        info["fixes"] = CORRECTED_FIXES
        info["fixes_info"] = FX.install_model_fixes(CORRECTED_FIXES, qa)
    else:
        info["fixes"] = []
        info["S-gen-pad"] = {"applied": True, "pad_token_id_old_new": RE.apply_gen_pad(qa)}
    ck = None
    if "checkpoint" in config:
        ck = RE.load_checkpoint(qa, config["checkpoint"], "peft-state-dict", config["quantization"])
    qa.to(0)
    sink = GT.GenTokenLog()
    info["recorder"] = GT.install(qa, sink)
    return qa, ck, info, sink, RE.runtime_settings(qa)


def generation_pass(qa, sink, statements, k, bs, out, eval_seed, parsers):
    import torch
    from models.loco.prompts import postprocess_answers
    from src.p4 import gen_tokens as GT

    torch.manual_seed(eval_seed)
    rng = hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest() if torch.cuda.is_available() else None
    d = out / f"gen_f{k}"
    d.mkdir(parents=True, exist_ok=True)
    log = d / "outputs.log"
    if log.exists():
        log.unlink()
    sink.start(GT.sidecar_path(log))
    ps = O.prompts(statements, k)
    rows, labs = [], []
    t = C.Timer()
    with open(log, "w", encoding="utf-8") as fh:
        for a, b in O.batches(len(ps), bs):
            batch = ps[a:b]
            answers = qa.infer_fact(batch)
            raw, lab = postprocess_answers(prompts=batch, answers=answers, prompt_format=k)
            for i, (p, r, lb) in enumerate(zip(batch, raw, lab)):
                s = statements[a + i]
                fh.write(f"{(s['statement_id'], p, r, lb)}\n")
                rows.append({"statement_id": s["statement_id"], "prompt": p, "answer": r, "upstream_label": int(lb)})
                labs.append(lb)
    gen_s = t.s()
    with open(GT.sidecar_path(log), encoding="utf-8") as f:
        lines = [json.loads(x)["new_ids"] for x in f if x.strip()]
    new_ids = O.check_sidecar(lines, len(ps), bs)
    O.check_outputs(rows, statements, k)
    for r, ids in zip(rows, new_ids):
        r["new_ids"] = ids
        r["first_id"] = GT.first_id(ids)
        r["classes"] = O.generation_classes(r["prompt"], r["answer"], ids, k, parsers)
    O.check_substring_identity(rows, labs, k)
    write_answers(d / "answers.tsv", rows)
    gzip_if_large(log)
    gzip_if_large(GT.sidecar_path(log))
    return rows, {"cuda_rng_sha256_before": rng, "generate_calls": len(lines), "generation_s": gen_s,
                  "recorder_errors": list(sink.errors), "rows": len(rows), "substring_identity": True, "sidecar_rows_equal": True,
                  "prompts_equal": True}


def reading_pass(qa, statements, k, bs, out, piece):
    import torch
    from src.p5b import prob_readout as PR

    aff, neg = O.labels(k)
    tok, model = qa.tokenizer, qa.model
    if tok.padding_side != "right":
        raise SystemExit(f"[6.6] tokenizer padding side is {tok.padding_side!r}, expected right (D37 c)")
    model.eval()
    ps = O.prompts(statements, k)
    recs, ids = [], None
    t = C.Timer()
    with torch.no_grad():
        for a, b in O.batches(len(ps), bs):
            batch = ps[a:b]
            r = PR.readings(model, tok, batch, aff, neg, 0)
            if not r["finite"]:
                raise SystemExit(f"[6.6] non-finite logit at the read position: format {k}, batch starting at row {a}")
            ids = r["ids"]
            pieces = tok.convert_ids_to_tokens(r["argmax"].tolist())
            for i, v in enumerate(PR.rows_from_readings(r, batch)):
                s = statements[a + i]
                v.update({"statement_id": s["statement_id"], "prompt_sha256": sha(batch[i]), "argmax_piece": pieces[i],
                          "id_aff": ids[0], "id_neg": ids[1]})
                v["classes"] = O.reading_classes(v, k, piece)
                recs.append(v)
    if tuple(ids) != V5_IDS[k]:
        raise SystemExit(f"[6.6] gathered ids {ids} differ from V5 {V5_IDS[k]}")
    d = out / f"prob_f{k}"
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / "records.jsonl.gz", "wt", encoding="utf-8") as fh:
        for v in recs:
            fh.write(json.dumps(v) + "\n")
    return recs, {"forward_s": t.s(), "gathered_ids": list(ids), "rows": len(recs)}


def main(argv=None):
    args = build_parser().parse_args(argv)
    timer = C.Timer()
    C.ensure_paths()
    config = json.loads((REPO / args.config).read_text())
    out = REPO / args.out_dir
    statements, chains, data_sha = O.load_data(REPO)
    data_rep = O.check_data(statements, chains, data_sha, O.EXPECTED_SHA)
    bs = eval_batch_size(config)
    if args.dry_run:
        return dry_run(args, config, statements, chains, data_rep, out, timer)
    readings = args.condition == "corrected" and not args.generation_only

    from src.diagnostics import rescore as RS
    qa, ck, info, sink, settings = load_model(config, args.condition)
    load_s = timer.s()
    parsers = RS.default_parsers(qa.tokenizer, with_ids=True)
    piece = parsers["first_token_piece"]
    print(f"[6.6] {args.tag}: loaded in {load_s} s, condition {args.condition}, checkpoint {(ck or {}).get('path', 'none (base model)')}", flush=True)
    res = C.base_record("6.6.2", args.tag)
    res.update({"phase": "6", "tag": args.tag, "config_path": args.config, "config": config, "condition": args.condition,
                "eval_seed": args.eval_seed, "generation_only": not readings, "checkpoint": ck, "data": data_rep,
                "seed": {"torch_setup": C.SEED, "python": C.SEED, "torch_per_format": args.eval_seed}, "batch_size": bs,
                "setup": info, "runtime": settings, "load_s": load_s, "formats": {}})
    if args.train_results:
        from src.diagnostics.released_eval import training_provenance

        res["checkpoint_training"] = training_provenance(args.train_results)
    for k in args.formats:
        rows, ginfo = generation_pass(qa, sink, statements, k, bs, out, args.eval_seed, parsers)
        res["formats"][str(k)] = {"generation": ginfo}
        print(f"[6.6] {args.tag} format {k}: generation {ginfo['generation_s']} s, {ginfo['generate_calls']} calls", flush=True)
    srcs_by_k = {}
    for k in args.formats:
        rows = []
        with open(out / f"gen_f{k}" / "answers.tsv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows.append({"statement_id": r["statement_id"], "first_id": None if r["first_id"] in ("", "None") else int(r["first_id"]),
                             "classes": {s: r[s] for s in O.GEN_SOURCES}})
        srcs = O.answers_by_source(rows, O.GEN_SOURCES)
        agree = None
        if readings:
            recs, rinfo = reading_pass(qa, statements, k, bs, out, piece)
            res["formats"][str(k)]["readings"] = rinfo
            srcs.update(O.answers_by_source(recs, O.READ_SOURCES))
            agree = O.agreement(rows, recs)
            print(f"[6.6] {args.tag} format {k}: readings {rinfo['forward_s']} s", flush=True)
        srcs_by_k[k] = (srcs, agree)
    for k, (srcs, agree) in srcs_by_k.items():
        m = {"format": k, "labels": list(O.labels(k)), "sources": {name: O.metric_block(statements, chains, ans) for name, ans in srcs.items()},
             "argmax_agreement": agree}
        C.write_json(out / f"metrics_f{k}.json", m)
        acc = {name: round(b["statement_accuracy"]["accuracy"], 4) for name, b in m["sources"].items()}
        res["formats"][str(k)]["statement_accuracy"] = acc
        print(f"[6.6] {args.tag} format {k}: statement accuracy {json.dumps(acc)}", flush=True)
    res["wall_time_s"] = timer.s()
    res["peak_mem_gb"] = C.peak_mem_gb()
    C.write_json(out / "results.json", res)
    print(f"[6.6] {args.tag}: done, wall {res['wall_time_s']} s, peak {res['peak_mem_gb']} GiB", flush=True)


if __name__ == "__main__":
    main()
