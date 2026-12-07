"""Re-score saved outputs logs under every parser of src/diagnostics/rescore.py. CPU only, no model.

For an evaluation run directory (scores.json written by src/diagnostics/released_eval.py) or a
training run directory (results.json written by src/p3/train_released.py), every recorded upstream
Trainer.score() call is re-scored from its outputs log:
  substring   the released rule; must reproduce every recorded score exactly (identity check),
  first_word  fix F4,
  label_prefix the secondary text parser of D27,
  first_token_piece, first_token_id  when the call has a --log-gen-tokens sidecar next to its log.
This gives the F4 numbers for runs that were evaluated without --fix-f4 (all of Phase 3, and the
F1-only checkpoint of Phase 4, which is evaluated exactly as in Phase 3), from the same generations.

The data are rebuilt as the drivers build them: random.seed(1337), then upstream
Trainer.prepare_data() (unmodified, called on a stand-in object since it needs no model), and the
split is checked against data/derived/splits.json (V11) before anything is scored.

Run through scripts/upstream_env.sh (D12), for example
  scripts/upstream_env.sh python /workspace/scripts/p4/rescore.py \
      --runs results/p3/all/4bit_f0_s1337 results/p3/all/4bit_f1_s1337 \
      --train-runs results/p3/3_all_published_f01_1337 --out results/p4/p3_rescored
Writes <out>/<run directory with / replaced by __>.json per run and <out>/index.json with the
identity results. Exit status 1 if any recorded score is not reproduced.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.diagnostics import rescore as RS  # noqa: E402
from src.diagnostics.released_eval import check_split  # noqa: E402


def load_data(batch_size=64, seed=C.SEED):
    """Upstream Trainer.prepare_data() without a model, after the drivers' Python seeding."""
    C.ensure_paths()
    from models.loco.trainer import Trainer

    random.seed(seed)
    stand_in = SimpleNamespace(model_net=SimpleNamespace(get_model_type=lambda: "decoder"), batch_size=batch_size, run_parallel=False)
    data = Trainer.prepare_data(stand_in)
    rep = check_split(data)
    if not rep["all_equal"]:
        raise SystemExit(f"[rescore] regenerated split differs from data/derived/splits.json: {json.dumps(rep)}")
    return data, rep


def calls_of(run_dir):
    """(kind, record, list of call dicts with mode, split, format, epoch, outputs_log, scores)."""
    d = REPO / run_dir
    if (d / "scores.json").exists():
        rec = json.loads((d / "scores.json").read_text())
        return "eval", rec, [{"mode": "test", "split": c["split"], "format": c["format"], "epoch": None,
                              "outputs_log": c["outputs_log"], "scores": c["scores"]} for c in rec["calls"]]
    if (d / "results.json").exists():
        rec = json.loads((d / "results.json").read_text())
        return "train", rec, [{"mode": c["mode"], "split": c["split"], "format": c["format"], "epoch": c.get("epoch"),
                               "outputs_log": c["outputs_log"], "scores": c["scores"]} for c in rec["score_calls"]]
    raise SystemExit(f"[rescore] {run_dir}: neither scores.json nor results.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="evaluation run directories (scores.json inside), repo-relative")
    ap.add_argument("--train-runs", nargs="*", default=[], help="training run directories (results.json inside), repo-relative")
    ap.add_argument("--out", required=True, help="output directory, repo-relative")
    args = ap.parse_args(argv)

    t0 = time.time()
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    data, split_check = load_data()
    from src.p4 import gen_tokens as GT

    text_parsers = RS.default_parsers()
    tok = None
    index = {"check": "rescore", "code_git_hash": C.git_hash(), "upstream_commit": C.UPSTREAM_COMMIT, "parsers": list(text_parsers) + ["first_token_piece, first_token_id where a sidecar exists"],
             "split_check": split_check, "runs": {}, "n_calls": 0, "n_calls_identical": 0, "n_scores_compared": 0}
    for run_dir in list(args.runs) + list(args.train_runs):
        kind, rec, calls = calls_of(run_dir)
        res = {"source": run_dir, "kind": kind, "run_id": rec.get("run_id"), "phase": rec.get("phase"), "variant": rec.get("variant"),
               "fixes": rec.get("fixes"), "source_code_git_hash": rec.get("code_git_hash"),
               "checkpoint": (rec.get("checkpoint") or {}).get("path") if kind == "eval" else None,
               "calls": []}
        for c in calls:
            sidecar = GT.resolve(GT.sidecar_path(REPO / c["outputs_log"]))
            parsers = text_parsers
            if sidecar is not None:
                tok = tok or C.load_tokenizer()
                parsers = RS.default_parsers(tok, with_ids=True)
            rescored = RS.rescore_call(REPO / c["outputs_log"], data, c["mode"], c["split"], c["format"], parsers,
                                       gen_tokens_path=sidecar)
            ident = RS.identity(c["scores"], rescored["substring"]["scores"])
            entry = {"mode": c["mode"], "split": c["split"], "format": c["format"], "epoch": c["epoch"],
                     "outputs_log": c["outputs_log"], "parsers": list(parsers), "substring_identity": ident}
            for name, r in rescored.items():
                blk = RS.block(r["scores"], c["mode"], c["split"], c["format"])
                blk["answer_counts"] = r["answer_counts"]
                blk["answer_counts_by_segment"] = r["answer_counts_by_segment"]
                blk["scores"] = r["scores"]
                entry[name] = blk
            res["calls"].append(entry)
            index["n_calls"] += 1
            index["n_calls_identical"] += int(ident["equal"])
            index["n_scores_compared"] += ident["n_keys"]
            fw = entry["first_word"]
            print(f"[rescore] {run_dir} {c['mode']} e{c['epoch']} {c['split']} f{c['format']}: identity {ident['equal']} "
                  f"({ident['n_keys']} scores, max diff {ident['max_abs_diff']}); substring avg6 {entry['substring']['avg6_recomputed']:.4f}, "
                  f"first-word avg6 {fw['avg6_recomputed']:.4f}, counts {fw['answer_counts']}", flush=True)
        name = run_dir.strip("/").replace("/", "__") + ".json"
        C.write_json(out / name, res)
        index["runs"][run_dir] = {"file": name, "n_calls": len(res["calls"]),
                                  "n_identical": sum(int(c["substring_identity"]["equal"]) for c in res["calls"])}
    index["wall_time_s"] = round(time.time() - t0, 1)
    C.write_json(out / "index.json", index)
    print(f"[rescore] {index['n_calls_identical']} of {index['n_calls']} calls reproduce every recorded score "
          f"({index['n_scores_compared']} scores compared); wall {index['wall_time_s']} s")
    if index["n_calls_identical"] != index["n_calls"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
