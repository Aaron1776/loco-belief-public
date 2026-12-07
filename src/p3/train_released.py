"""Phase 3, task 3.2: released training (upstream Trainer.run_train) on our stack.

Replays upstream run.py as `python run.py --config <cfg> --constraint_type <variant>` would run it
(scripts/train_llama.sh), up to and including the unmodified upstream `trainer.run_train(mode)`.
run_train as released (trainer.py L141 to 188): before every epoch e, score(val, calibration,
formats 0 and 1) with generate plus WikiText-2 perplexity (epoch_eval, L190 to 195); one training
epoch over the calibration training constraints, one format drawn at random per batch from 0 and 1
(L230, plan C5); save_model to <checkpoints_path>/epoch-<e>-<variant>_Llama-2-7b-hf (L165 to 166);
after the last epoch a final test score on calibration and silver, formats 0 and 1 (L171 to 174),
and a second save to the last epoch path (L186 to 187). The upstream trainer and loss are not
changed (D19: as released, no Phase 4 fixes).

Deviations from `python run.py`, all outside upstream code and all recorded in results.json:
  S-wandb   as V10 (src/diagnostics/released_eval.import_upstream_run): run.py imports wandb,
            which is not installed (D8); an empty module sits in sys.modules only during
            `import run`. `import run` also executes run.py's top-level
            torch.autograd.set_detect_anomaly(True) (L17, plan C17), kept on unless
            --no-detect-anomaly is passed (a deviation that needs approval; logged).
  S-gen-pad (flag --gen-pad-from-tokenizer, default off): after QA() is built, the HF model's
            generation_config.pad_token_id is set to the tokenizer's pad id (4-bit path: eos, 2).
            The in-run validation and final test call upstream infer_fact, which passes no
            pad_token_id, so generate would fill finished rows with the snapshot's 32000 and crash
            (verification V10). Training itself never calls generate.
  ckpt path run.py passes the relative "checkpoints" (L59); scripts/upstream_env.sh runs in a
            temporary directory that is deleted on exit, so the driver passes an absolute path
            <repo>/checkpoints/<run_id> and creates it (upstream save_model uses os.mkdir).
  observers Wrappers on the Trainer instance and on random.choice that call the original and record;
            no computation or RNG consumption changes: prepare_data (asserts the frozen V11 split,
            data/derived/splits.json, after its single call; a second call would advance Python
            random and change the per-batch format draws), epoch_eval and epoch (epoch counter,
            random.getstate() and torch RNG hashes at epoch start, wall, mean loss, allocator peak,
            format draw counts), log_step (per-batch training loss to train_log.jsonl), score
            (outputs log per call into the results directory, as V10; returned score dict),
            save_model (path and sha256 of every saved file), random.choice (delegates to the
            original; counts draws from [0, 1] inside a training epoch, trainer.py L230).
Run through scripts/upstream_env.sh (D12) inside the `loco` container (D6).

Phase 4 (plan section 8, D26, D27) uses the same driver. All of the following are off by default,
and with none of them given the run is the Phase 3 run (same argument values, empty "fixes" list,
same run id and results path; tests/test_p4_flags.py):
  --fix-f<n>  one flag per fix registered in src/fixes (object replacement only, see that package);
              the ids go to the "fixes" list of results.json and into the default run id.
  --phase     plan phase written to results.json and used in the default run id and results path.
  --observe-e1  train_log.jsonl also gets, per batch, the number of E1-pattern samples
              (src/p4/observe.py; counted on the arguments the trainer passes to sl(), no effect on
              them) and the prompt format drawn for the batch (the value random.choice returned).
  --log-gen-tokens  the generated token ids of every validation and test row go to
              <outputs log>.gen_tokens.jsonl (observer on generate, src/p4/gen_tokens.py).
  --smoke-batches N  wiring check, never a reported result: one epoch over the first N training
              batches, every fact loader cut to N batches, run id prefixed "smoke_".

Phase 5 (plan section 9, D29 c, D30) adds, again off by default and with none given the Phase 4
driver (tests/test_p5_flags.py):
  --readout published|renormalized  src/p5/readout.py; renormalized requires --fix-f2 and is
              installed over F2's function. When given, results.json gets the "p5" block
              (src/p5/flags.record_block) and the readout goes into the default run id.
  --log-space-wmc  src/p5/log_wmc.py, a constraint-manager mixin first in the MRO: the model count
              as a logsumexp over models of the renormalized readout's log-probabilities, no EPS.
              Requires --readout renormalized and --fix-f1. Run id suffix _LS; a renormalized run
              without it gets _EPS (the single-factor check of D29 c).
P7 (D38, D39), off by default:
  --label-mass-weight W  src/p7: above 0 the label-mass readout (src/p7/mass_readout.py) is installed
              over the renormalized one and LabelMassMixin (src/p7/mass_wmc.py) goes first in the MRO;
              loss = renormalized log-space loss + W x sum of -log label-pair mass over samples and slots.
              train_log rows gain sl_renormalized and sl_mass. Requires --readout renormalized
              --log-space-wmc. Run id suffix _M<W>.
  --log-grad-norm  smoke runs with W > 0: rows also carry the gradient norms of the two parts and the
              total over the trainable parameters.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import shlex
import sys
import time
from pathlib import Path

from src import fixes as FX
from src.diagnostics import common as C
from src.diagnostics import rescore as RS
from src.diagnostics.released_eval import apply_gen_pad, check_split, import_upstream_run, runtime_settings
from src.p4 import gen_tokens as GT
from src.p4 import observe as OB
from src.p5 import flags as P5
from src.p5 import readout as P5R

TRAIN_FORMAT = "f01"
TRAIN_FORMAT_NOTE = "formats 0 and 1 drawn at random per batch (trainer.py L230)"
ENV_KEYS = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TQDM_MININTERVAL", "CUDA_VISIBLE_DEVICES", "HF_HOME",
            "LOCO_DATA_DIR", "LOCO_REPO_ROOT", "PYTHONDONTWRITEBYTECODE")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hash_dir(path):
    """{relative file path: sha256} for every file under path, sorted."""
    root = Path(path)
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def py_random_sha():
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()


def torch_rng_sha():
    import torch

    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


def cuda_rng_sha():
    import torch

    return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest() if torch.cuda.is_available() else None


def alloc_peak_gb():
    return C.peak_mem_gb()


def reset_alloc_peak():
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class Recorder:
    """Holds the results record and the observation state shared by the wrappers."""

    def __init__(self, out_dir, rec):
        self.out = out_dir
        self.rec = rec
        self.timer = C.Timer()
        self.cur_epoch = None
        self.in_epoch = False
        self.format_counts = None
        self.batch_idx = 0
        self.global_peak = 0.0
        self.batch_e1 = None      # --observe-e1: E1-pattern count of the current batch
        self.batch_format = None  # format drawn for the current batch (written with --observe-e1)
        self.smoke_batches = None  # --smoke-batches
        self.gen_log = None        # --log-gen-tokens
        self.mass_mgr = None       # --label-mass-weight > 0: the manager whose last_parts are logged
        self.train_log = open(out_dir / "train_log.jsonl", "a")

    def note_peak(self):
        p = alloc_peak_gb()
        self.global_peak = max(self.global_peak, p)
        return p

    def write(self):
        self.rec["wall_time_s"] = self.timer.s()
        self.rec["peak_mem_gb"] = max(self.global_peak, alloc_peak_gb())
        C.write_json(self.out / "results.json", self.rec)


def install_wrappers(trainer, R):
    """Wrap Trainer instance methods and random.choice (observation only; originals always called)."""
    import torch

    orig_prepare = trainer.prepare_data
    orig_epoch_eval = trainer.epoch_eval
    orig_epoch = trainer.epoch
    orig_log_step = trainer.log_step
    orig_score = trainer.score
    orig_save = trainer.save_model
    orig_choice = random.choice

    def prepare_data():
        data = orig_prepare()
        rep = check_split(data)
        R.rec["split_check"] = rep
        print(f"[p3] split vs data/derived/splits.json: {json.dumps(rep)}")
        if not rep["all_equal"]:
            R.write()
            raise SystemExit("[p3] regenerated split differs from the frozen V11 split; stopping")
        R.rec["train_batches_per_epoch"] = len(data["constraints"]["train"])
        R.rec["train_constraints"] = len(data["constraints"]["train"].dataset)
        R.rec["loader_batch_size"] = data["constraints"]["train"].batch_size
        if R.smoke_batches:
            R.rec["smoke"]["sizes"] = truncate_for_smoke(data, R.smoke_batches)
            print(f"[p4] SMOKE: loaders cut to {R.smoke_batches} batches: {json.dumps(R.rec['smoke']['sizes'])}")
        R.write()
        return data

    def epoch_eval(data, epoch):
        R.cur_epoch = epoch
        return orig_epoch_eval(data=data, epoch=epoch)

    def choice(seq):
        v = orig_choice(seq)
        if R.in_epoch and list(seq) == [0, 1]:
            R.format_counts[str(v)] += 1
            R.batch_format = v
        return v

    def epoch(constraints, epoch=None):
        R.cur_epoch = epoch
        R.batch_idx = 0
        R.format_counts = {"0": 0, "1": 0}
        entry = {
            "epoch": epoch,
            "py_random_state_sha256_at_start": py_random_sha(),
            "torch_cpu_rng_sha256_at_start": torch_rng_sha(),
            "cuda_rng_sha256_at_start": cuda_rng_sha(),
            "n_batches": len(constraints),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        R.note_peak()
        reset_alloc_peak()
        t0 = time.time()
        R.in_epoch = True
        try:
            res = orig_epoch(constraints, epoch=epoch)
        finally:
            R.in_epoch = False
        entry["wall_s"] = round(time.time() - t0, 1)
        entry["mean_loss"] = float(res.item())
        entry["format_draws"] = dict(R.format_counts)
        entry["alloc_peak_gb"] = R.note_peak()
        entry["anomaly_detection"] = torch.is_anomaly_enabled()
        R.rec["epochs"].append(entry)
        R.train_log.flush()
        print(f"[p3] epoch {epoch}: {entry['wall_s']} s, mean loss {entry['mean_loss']:.6f}, "
              f"format draws {entry['format_draws']}, alloc peak {entry['alloc_peak_gb']} GiB")
        R.write()
        return res

    def log_step(log, progressbar=None):
        if "train/loss" in log:
            row = {"epoch": R.cur_epoch, "batch": R.batch_idx, "loss": log["train/loss"], "t": round(time.time(), 1)}
            if R.batch_e1 is not None:
                row["n_e1"] = R.batch_e1
                row["format"] = R.batch_format
            if R.mass_mgr is not None:
                parts = getattr(R.mass_mgr, "last_parts", None)
                if parts is None:
                    raise RuntimeError("[p7] label-mass run: the manager recorded no loss parts for this batch")
                row.update(parts)
                R.mass_mgr.last_parts = None
            R.train_log.write(json.dumps(row) + "\n")
            R.batch_idx += 1
            if R.batch_idx % 50 == 0 or R.batch_e1 is not None:  # with --observe-e1 every row is on disk at once
                R.train_log.flush()
        return orig_log_step(log=log, progressbar=progressbar)

    def score(data, mode, split, prompt_idx=0):
        tag = f"outputs_{mode}_e{R.cur_epoch}_{split}_f{prompt_idx}.log" if mode == "val" else f"outputs_{mode}_{split}_f{prompt_idx}.log"
        log_path = R.out / tag
        if log_path.exists():
            log_path.unlink()
        trainer.path_outputs_log = str(log_path)
        if R.gen_log is not None:
            R.gen_log.start(GT.sidecar_path(log_path))
        R.note_peak()
        reset_alloc_peak()
        t0 = time.time()
        scores = orig_score(data=data, mode=mode, split=split, prompt_idx=prompt_idx)
        call = {
            "mode": mode, "split": split, "format": prompt_idx, "epoch": R.cur_epoch if mode == "val" else None,
            "score_s": round(time.time() - t0, 1), "alloc_peak_gb": R.note_peak(),
            "scores": {k: float(v) for k, v in scores.items()},
            "outputs_log": str(log_path.relative_to(C.REPO_ROOT)),
        }
        if R.gen_log is not None:
            try:
                from models.loco.prompts import FORMATS as _FORMATS

                call["gen_tokens"] = GT.first_id_summary(R.gen_log.path, trainer.model_net.tokenizer,
                                                         (_FORMATS[prompt_idx]["label"], _FORMATS[prompt_idx]["negative"]))
                call["gen_tokens"]["file"] = str(R.gen_log.path.relative_to(C.REPO_ROOT))
                call["gen_tokens"]["observer_errors"] = list(R.gen_log.errors)
            except Exception as e:  # noqa: BLE001
                call["gen_tokens"] = {"error": f"{type(e).__name__}: {e}"}
        R.rec["score_calls"].append(call)
        if mode == "test":
            prefix = f"test/prompt{prompt_idx}_{split}_"
            R.rec["eval"][f"beliefbank/{split}/format{prompt_idx}"] = {
                "note": "upstream run_train final test (trainer.py L171 to 174), in-run, eval batch "
                        f"{trainer.batch_size}; the Phase 3 reported evaluation is P3-eval's",
                "factuality_f1": float(scores[prefix + "f1"]),
                "consistency": {k[len(prefix):]: float(v) for k, v in scores.items() if k.startswith(prefix) and k != prefix + "f1"},
                "n_eval_repeats": 1,
            }
        if "F4" in R.rec["fixes"]:
            # F4 (D27): the same generations re-scored; never allowed to stop a training run
            try:
                rescored = RS.rescore_call(log_path, data, mode, split, prompt_idx,
                                           RS.default_parsers(trainer.model_net.tokenizer, with_ids=R.gen_log is not None),
                                           gen_tokens_path=None if R.gen_log is None else R.gen_log.path)
                entry = RS.eval_entry(call["scores"], rescored, mode, split, prompt_idx)
                call["rescored"] = entry
                if mode == "test":
                    entry["note"] = R.rec["eval"][f"beliefbank/{split}/format{prompt_idx}"]["note"]
                    R.rec["eval"][f"beliefbank/{split}/format{prompt_idx}"] = entry
                ident = entry["substring_identity"]
                print(f"[p4] F4 {mode} epoch {R.cur_epoch} {split} format {prompt_idx}: first-word f1 {entry['factuality_f1']:.4f}, "
                      f"counts {entry['answer_counts']}; substring identity {ident['equal']} over {ident['n_keys']} scores")
                if not ident["equal"]:
                    print(f"[p4] WARNING: re-scoring with the substring rule does not reproduce upstream: {json.dumps(ident)}")
            except Exception as e:  # noqa: BLE001
                call["rescored"] = {"error": f"{type(e).__name__}: {e}"}
                print(f"[p4] WARNING: F4 re-scoring failed for {mode} {split} format {prompt_idx}: {type(e).__name__}: {e}")
        print(f"[p3] score {mode} epoch {R.cur_epoch} {split} format {prompt_idx}: {call['score_s']} s")
        R.write()
        return scores

    def save_model(path):
        t0 = time.time()
        orig_save(path)
        entry = {"epoch": R.cur_epoch, "path": os.path.abspath(path), "save_s": round(time.time() - t0, 1),
                 "files_sha256": hash_dir(path), "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        R.rec["checkpoints"].append(entry)
        print(f"[p3] saved checkpoint {entry['path']} ({len(entry['files_sha256'])} files)")
        R.write()

    trainer.prepare_data = prepare_data
    trainer.epoch_eval = epoch_eval
    trainer.epoch = epoch
    trainer.log_step = log_step
    trainer.score = score
    trainer.save_model = save_model
    random.choice = choice


class FirstBatches:
    """The first n batches of a loader, with the loader's own iterator behavior.

    Every iter() call creates the loader's iterator at once, exactly as iter(loader) does, and
    yields at most n batches from it. This matters for the random stream: upstream's trainer wraps
    the loader in tqdm.auto's tqdm (tqdm_asyncio), whose constructor already calls iter() on it
    once, and the for loop calls iter() again; each DataLoader iterator draws a seed from the
    torch generator when it is created, and the sampler draws the permutation seed at the first
    batch. So the permutation seed of an epoch is the third draw after the epoch starts. A lazy
    generator here would skip the first of these draws and give other batches than the full run
    (found with the smoke run smoke_r2, verification 4.1)."""

    def __init__(self, loader, n):
        self.loader, self.n = loader, n

    def __len__(self):
        return min(self.n, len(self.loader))

    def __iter__(self):
        import itertools

        return itertools.islice(iter(self.loader), self.n)


def truncate_for_smoke(data, n):
    """--smoke-batches: keep the first n training batches (FirstBatches) and the first n batches of
    every fact loader (same batch size, same order). Returns the resulting sizes."""
    from torch.utils.data import DataLoader
    from dataset.dataset import TorchDataset

    data["constraints"]["train"] = FirstBatches(data["constraints"]["train"], n)
    sizes = {"train_batches": len(data["constraints"]["train"])}
    for mode in ("val", "test"):
        for key, loader in list(data["facts"][mode].items()):
            bs = loader.batch_size
            data["facts"][mode][key] = DataLoader(TorchDataset(loader.dataset.samples[: n * bs]), batch_size=bs, shuffle=False)
            sizes[f"{mode}/{key}"] = len(data["facts"][mode][key].dataset)
    return sizes


def default_run_id(phase, variant, torch_seed, fixes, smoke_batches=None, readout="published", p5_suffix=""):
    """<phase>_<variant>_<readout>_f01_<seed> (plan section 12), plus '_F<digits>' when fixes are
    on, the Phase 5 suffix (src/p5/flags.run_id_suffix) and a 'smoke_' prefix for a smoke run.
    Phase 3 with no fix: 3_<variant>_published_f01_<seed>."""
    rid = f"{phase}_{variant}_{readout}_{TRAIN_FORMAT}_{torch_seed}{FX.run_id_suffix(fixes)}{p5_suffix}"
    return f"smoke_{rid}" if smoke_batches else rid


def default_out_dir(phase, run_id):
    return f"results/p{phase}/{run_id}"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="training config JSON (repo-relative or absolute), with constraint_type")
    ap.add_argument("--torch-seed", type=int, default=C.SEED, help="torch.manual_seed (run.py L28; 1337 as released)")
    ap.add_argument("--py-seed", type=int, default=C.SEED, help="random.seed (run.py L29; 1337 as released)")
    ap.add_argument("--gen-pad-from-tokenizer", action="store_true",
                    help="shim S-gen-pad: generation_config.pad_token_id = tokenizer.pad_token_id (default off: as released)")
    ap.add_argument("--no-detect-anomaly", action="store_true",
                    help="deviation: turn off run.py's torch.autograd.set_detect_anomaly(True) after import (default off)")
    ap.add_argument("--checkpoints-dir", default="checkpoints", help="repo-relative parent of <run_id>/ (gitignored)")
    ap.add_argument("--run-id", default=None, help="default <phase>_<variant>_published_f01_<torch seed>[_F<fix digits>] (plan section 12)")
    ap.add_argument("--out-dir", default=None, help="results directory, repo-relative (default results/p<phase>/<run_id>)")
    ap.add_argument("--phase", default="3", help="plan phase written to results.json (default 3)")
    ap.add_argument("--observe-e1", action="store_true",
                    help="log the E1-pattern sample count and the drawn format of every training batch to train_log.jsonl (default off)")
    ap.add_argument("--log-gen-tokens", action="store_true",
                    help="record the generated token ids per row in <outputs log>.gen_tokens.jsonl (observation only, default off)")
    ap.add_argument("--smoke-batches", type=int, default=None,
                    help="wiring check only: one epoch over the first N training batches, fact loaders cut to N batches")
    FX.add_fix_arguments(ap)
    P5.add_arguments(ap)
    return ap


def run(argv=None):
    args = build_parser().parse_args(argv)
    fixes = FX.fix_ids(args)
    P5.check(args, fixes)

    C.ensure_paths()
    cfg_path = args.config if os.path.isabs(args.config) else str(C.REPO_ROOT / args.config)
    with open(cfg_path) as f:
        config = json.load(f)
    variant = config["constraint_type"]
    assert variant in ("implication", "negation", "all"), variant
    # run.py __main__ (L123 to 136): --constraint_type sets config["constraint_type"] (already in our
    # config); no --model, --quantization, --checkpoint; no --lr_scheduler, so lr_scheduler is False.
    config["lr_scheduler"] = False
    assert config["task"] == "train", config["task"]
    assert "checkpoint" not in config, "training from the base model: config must not name a checkpoint"

    if args.smoke_batches:
        config["epochs"] = 1
    run_id = args.run_id or default_run_id(args.phase, variant, args.torch_seed, fixes, args.smoke_batches,
                                           readout=P5.readout_of(args), p5_suffix=P5.run_id_suffix(args))
    if args.smoke_batches and not run_id.startswith("smoke_"):
        raise SystemExit("[p4] a --smoke-batches run must have a run id starting with smoke_")
    out = C.REPO_ROOT / (args.out_dir or default_out_dir(args.phase, run_id))
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = C.REPO_ROOT / args.checkpoints_dir / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[p3] run_id {run_id}; config {args.config}: {json.dumps(config)}")
    print(f"[p3] results {out}; checkpoints {ckpt_dir}")

    # run.py top level: imports and torch.autograd.set_detect_anomaly(True); main() is not called
    _, stub = import_upstream_run()
    import torch
    from torch.optim import AdamW
    from utils.constraints import ConstraintManager  # noqa: F401  (run.py L11; built through FX below)
    from models.loco.model import QA
    from models.loco.trainer import Trainer, DEFAULT_CONFIG

    if args.no_detect_anomaly:
        torch.autograd.set_detect_anomaly(False)
    print(f"[p3] S-wandb: empty wandb module used for `import run`: {stub}; "
          f"anomaly detection: {torch.is_anomaly_enabled()}")

    rec = C.base_record(f"{args.phase}.2", run_id)
    rec.update({
        "phase": args.phase,
        "variant": variant,
        "readout": P5.readout_of(args),
        "fixes": fixes,
        "train_format": TRAIN_FORMAT,
        "train_format_note": TRAIN_FORMAT_NOTE,
        "seed": {"torch": args.torch_seed, "python": args.py_seed},
        "config_path": args.config,
        "config": config,
        "command_line": " ".join(shlex.quote(a) for a in sys.argv),
        "argv": sys.argv,
        "python_executable": sys.executable,
        "cwd": os.getcwd(),
        "hostname": platform.node(),
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
        "shims": {"S-wandb": stub, "S-gen-pad": {"applied": args.gen_pad_from_tokenizer, "pad_token_id_old_new": None}},
        "detect_anomaly": torch.is_anomaly_enabled(),
        "checkpoints_dir": str(ckpt_dir),
        "epochs": [],
        "score_calls": [],
        "checkpoints": [],
        "final_checkpoint": None,
    })
    if P5.explicit(args):
        rec["p5"] = P5.record_block(args, config)
    if args.smoke_batches:
        rec["smoke"] = {"batches": args.smoke_batches, "note": "wiring check, not a result; epochs set to 1"}
    R = Recorder(out, rec)
    R.smoke_batches = args.smoke_batches
    R.write()

    # run.py main(rank=0, world_size=1, run_parallel=False), L27 to 69
    torch.manual_seed(args.torch_seed)
    random.seed(args.py_seed)
    if "quantization" not in config:
        config["quantization"] = False
    reset_alloc_peak()
    t0 = time.time()
    model = QA(
        quantization=config["quantization"],
        model_hf_name=config["model"],
        factuality=config["factuality"] if "factuality" in config else DEFAULT_CONFIG["factuality"],
        use_table_truth=config["use_table_truth"] if "use_table_truth" in config else DEFAULT_CONFIG["use_table_truth"],
        gpu_id=0,
    )
    if args.gen_pad_from_tokenizer:
        old_new = apply_gen_pad(model)
        rec["shims"]["S-gen-pad"]["pad_token_id_old_new"] = old_new
        print(f"[p3] S-gen-pad: generation_config.pad_token_id {old_new[0]} -> {old_new[1]}")
    # run.py L43: ConstraintManager(); with loss fixes, the same class with their mixins on top
    constraints = FX.build_constraint_manager(fixes, extra_mixins=P5.extra_mixins(args))
    if fixes:
        rec["fixes_info"] = FX.install_model_fixes(fixes, model)
        rec["fixes_info"]["constraint_manager"] = {"class": type(constraints).__name__,
                                                   "mro": [c.__name__ for c in type(constraints).__mro__[:-1]]}
        print(f"[p4] fixes {fixes}: {json.dumps(rec['fixes_info'])}")
    if P5.explicit(args):
        # after the fixes: the renormalized readout is installed over F2's function
        rec["p5"]["readout_info"] = P5R.install(P5.readout_of(args), model.tokenizer)
        rec["p5"]["constraint_manager_mro"] = [c.__name__ for c in type(constraints).__mro__[:-1]]
        print(f"[p5] readout: {json.dumps(rec['p5']['readout_info'])}")
    if P5.mass_weight(args) > 0:
        from src.p7 import mass_readout as P7MR

        rec["p5"]["mass_readout_info"] = P7MR.install()
        R.mass_mgr = constraints
        print(f"[p7] label-mass weight {P5.mass_weight(args)}: {json.dumps(rec['p5']['mass_readout_info'])}")
    if args.log_gen_tokens:
        R.gen_log = GT.GenTokenLog()
        rec["log_gen_tokens"] = GT.install(model, R.gen_log)
    if args.observe_e1:
        def _on_count(k):
            R.batch_e1 = k
        OB.observe_sl(constraints, _on_count)
        rec["observe_e1"] = True
    optimizer = AdamW(model.parameters(), lr=config["lr"])
    model.to(0)
    if getattr(args, "log_grad_norm", False):
        constraints.grad_params = [prm for prm in model.parameters() if prm.requires_grad]
        rec["p5"]["log_grad_norm"] = {"parameters": len(constraints.grad_params),
                                      "elements": sum(prm.numel() for prm in constraints.grad_params)}
    trainer = Trainer(model=model, lr=config["lr"], constraint_mg=constraints, wandb=None,
                      checkpoints_path=str(ckpt_dir), optimizer=optimizer, gpu_id=0,
                      config=config, run_parallel=False, val_interval=config["val_interval"])
    rec["load_s"] = round(time.time() - t0, 1)
    rec["runtime"] = runtime_settings(model)
    rec["runtime"]["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rec["runtime"]["total_params"] = sum(p.numel() for p in model.parameters())
    rec["runtime"]["optimizer"] = {"class": type(optimizer).__name__,
                                   "defaults": {k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v))
                                                for k, v in optimizer.defaults.items()}}
    rec["runtime"]["py_random_state_sha256_after_setup"] = py_random_sha()
    rec["eval_batch_size"] = trainer.batch_size
    rec["accumulation_steps"] = trainer.accumulation_steps
    rec["lr_scheduler"] = trainer.LRscheduler is not None
    rec["upstream_ckpt_name"] = trainer.ckpt_name
    print(f"[p3] runtime: {json.dumps(rec['runtime'])}")
    print(f"[p3] trainer.batch_size {trainer.batch_size}, accumulation {trainer.accumulation_steps}, load {rec['load_s']} s")
    R.write()

    install_wrappers(trainer, R)

    # run.py L68 to 69
    trainer.run_train(mode=config["training"])

    last = [c for c in rec["checkpoints"] if c["path"].endswith(f"epoch-{config['epochs'] - 1}-{trainer.ckpt_name}")]
    if last:
        fin = last[-1]
        rec["final_checkpoint"] = {
            "path": fin["path"],
            "adapter_sha256": {k: v for k, v in fin["files_sha256"].items() if k.startswith("adapter")},
            "files_sha256": fin["files_sha256"],
            "saved_twice_identical": (len(last) >= 2 and last[-2]["files_sha256"] == last[-1]["files_sha256"]),
        }
    R.train_log.close()
    R.write()
    print(f"[p3] done: wall {rec['wall_time_s']} s, allocator peak {rec['peak_mem_gb']} GiB")
    return rec
