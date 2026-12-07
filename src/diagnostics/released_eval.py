"""V10 / V8: run the released BeliefBank evaluation (upstream Trainer.score) on our stack.

Replays upstream run.py as `python run.py --config <cfg> --constraint_type all` would run it
(scripts/eval_llama.sh), up to the Trainer, then calls the unmodified upstream
Trainer.prepare_data() and Trainer.score(data, "test", split, k) in run_eval's order
(trainer.py L127 to 134: for each format, calibration then silver). Formats 4 to 7 and the
WikiText perplexity that run_eval runs afterwards are not run.

Deviations from `python run.py`, all outside upstream code:
  S-wandb  run.py imports wandb at top level (L4); wandb is not installed (D8). The modules run.py
           imports after wandb (utils.constraints, models.loco.model, models.loco.trainer, which
           pull in transformers, peft, accelerate) are imported first, while wandb is absent; then
           an empty module is put in sys.modules for `import run` only and removed right after, so
           library availability checks (accelerate calls importlib.util.find_spec("wandb")) see
           no wandb. run.py keeps its global name bound to the empty module; the config has wandb
           false, so nothing calls it.
  seeds    torch.manual_seed(--torch-seed) then random.seed(--py-seed), as run.py L28 to 29. Both
           default to 1337 (as released). V8 varies only the torch seed (sampling); Python random
           drives the split (get_splits, random.sample) and stays at 1337.
  logs     Trainer.path_outputs_log (set in Trainer.__init__ to a cwd file) is reassigned per
           score() call so upstream's own outputs log lands in the results directory.
  S-gen-pad  (flag --gen-pad-from-tokenizer, default off) after QA() is built, sets the HF model's
           generation_config.pad_token_id to the tokenizer's pad_token_id. As released, infer_fact
           (model.py L311) passes no pad_token_id, so generate fills rows that already emitted EOS
           with generation_config.pad_token_id = 32000 (NousResearch generation_config.json), an id
           outside the 32,000-row embedding, and the next decoding step fails with a CUDA
           device-side assert (verification V10). Rows that have not finished are unaffected.
  limit    --limit-batches N replaces the three fact loaders of a split with their first N
           batches (timing probe only; never used for reported numbers).
  checkpoint (Phase 3, task 3.3, D21) --checkpoint <dir> puts the adapter directory into the
           config as run.py's --checkpoint flag does (L132 to 133) and replays run.py L47 to 49
           (`model.model.load_adapter(config["checkpoint"])`, after the optimizer is built and
           before `model.to(0)`). With the released eval config (quantization false) model.model is
           the plain transformers model and load_adapter is transformers' PeftAdapterMixin, which
           injects the LoRA layers and loads the weights: Path A, "as released". With a 4-bit config
           model.model is a PeftModel whose load_adapter requires an adapter name, so run.py L49
           raises TypeError there; --checkpoint-load peft-state-dict (Path B, the training-time
           view) instead copies the adapter weights into the already-wrapped PEFT model with
           peft's set_peft_model_state_dict after checking that the checkpoint's adapter config
           equals the LoraConfig QA() built. In both paths every tensor of
           adapter_model.safetensors is compared with the model's LoRA parameter after loading.
  S-peft-torchao (flag --peft-no-torchao, default off; D21 note) peft 0.21.0's LoRA dispatcher
           asks peft.import_utils.is_torchao_available() for every plain nn.Linear target
           (tuners/lora/torchao.py L160), and that function raises ImportError when the installed
           torchao is older than 0.16.0 (import_utils.py; the NGC image ships torchao 0.14.0+git,
           env/lock-spark.txt). The 4-bit paths never reach it (the bitsandbytes dispatcher matches
           Linear4bit first, lora/model.py L421 to 441), Path A does. The shim replaces
           peft.tuners.lora.torchao.is_torchao_available with a function returning False, so
           dispatch_torchao returns None as it would for plain weights with any torchao version
           (L162 to 167 wrap only TorchAOBaseTensor weights) and dispatch_default builds the
           standard LoRA Linear. Same workaround as the V11 harness (P2-core).
  fixes    (Phase 4, D27) --fix-f3, --fix-f4, --fix-f7: the generation and scoring fixes registered
           in src/fixes, each off by default; the ids go to the "fixes" list of scores.json. The loss
           and readout fixes (F1, F2, F6) act only in training and have no flag here.
           --log-gen-tokens (default off) records the generated token ids of every row next to the
           outputs log (observer on generate, src/p4/gen_tokens.py; no effect on the generations).
           --train-results <results.json> copies the run id and fixes of the training run that
           produced the checkpoint into the record.
Run through scripts/upstream_env.sh (D12).
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import types
from pathlib import Path

from src import fixes as FX

from . import common as C
from . import eval_outputs as EO
from . import rescore as RS
from src.p4 import gen_tokens as GT

EVAL_FIXES = ("F3", "F4", "F7")  # fixes that act in evaluation (generation and scoring)
SEGMENTS = ("complete", "antecedents", "consequents")
LOADER_KEYS = {"complete": "{split}", "antecedents": "{split}_antecedents", "consequents": "{split}_consequents"}
PAPER_KEYS = ("f1", "consistency", "inverse_consistency", "negation_consistency", "self_consistency",
              "self_inverse_consistency")


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _key(s):
    return [s["subject"], s["predicate"]]


def import_upstream_run():
    """S-wandb: import upstream run.py (its top level runs) with a temporary empty wandb module.

    Returns (module, stub_used)."""
    import importlib.util

    # run.py's imports after `import wandb`, loaded while wandb is absent
    import torch.multiprocessing  # noqa: F401
    import torch.distributed  # noqa: F401
    import utils.constraints  # noqa: F401
    import models.loco.model  # noqa: F401
    import models.loco.trainer  # noqa: F401

    stub = importlib.util.find_spec("wandb") is None
    if stub:
        sys.modules["wandb"] = types.ModuleType("wandb")
    try:
        import run as upstream_run
    finally:
        if stub:
            del sys.modules["wandb"]
    return upstream_run, stub


def check_split(data):
    """Compare the regenerated split with data/derived/splits.json (V11). Returns a report dict."""
    frozen = json.loads((C.REPO_ROOT / "data" / "derived" / "splits.json").read_text())
    t = data["facts"]["test"]
    rep = {}
    cal_train = [_key(s) for s in t["calibration_antecedents"].dataset.samples]
    cal_test = [_key(s) for s in t["calibration_consequents"].dataset.samples]
    cal_val = [_key(s) for s in data["facts"]["val"]["calibration"].dataset.samples]
    fc = frozen["calibration"]
    rep["calibration_train_equal"] = cal_train == fc["train"]
    rep["calibration_test_equal"] = cal_test == fc["test"]
    rep["calibration_val_equal"] = cal_val == fc["val"]
    fs = frozen["silver"]
    sil_complete = [_key(s) for s in t["silver"].dataset.samples]
    sil_train = [_key(s) for s in t["silver_antecedents"].dataset.samples]
    sil_test = [_key(s) for s in t["silver_consequents"].dataset.samples]
    rep["silver_train_size_equal"] = len(sil_train) == fs["train_size"]
    rep["silver_test_size_equal"] = len(sil_test) == fs["test_size"]
    # silver val is not returned by get_dataset; it is the complete set minus train and test
    used = {tuple(k) for k in sil_train} | {tuple(k) for k in sil_test}
    sil_val = sorted(tuple(k) for k in sil_complete if tuple(k) not in used)
    rep["silver_val_set_equal"] = sil_val == sorted(tuple(k) for k in fs["val"])
    rep["all_equal"] = all(v for v in rep.values())
    return rep


def hf_model(qa):
    """The underlying transformers model (unwraps the PEFT wrapper of the 4-bit path)."""
    m = qa.model
    return m.get_base_model() if hasattr(m, "get_base_model") else m


def apply_gen_pad(qa):
    """S-gen-pad. Returns (old, new) generation_config.pad_token_id."""
    gc = hf_model(qa).generation_config
    old = gc.pad_token_id
    gc.pad_token_id = qa.tokenizer.pad_token_id
    return old, gc.pad_token_id


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_files(ckpt):
    """Resolve the adapter directory (repo-relative or absolute) and its two files."""
    d = Path(ckpt) if os.path.isabs(ckpt) else C.REPO_ROOT / ckpt
    cfg_path, weights = d / "adapter_config.json", d / "adapter_model.safetensors"
    if not cfg_path.exists() or not weights.exists():
        raise SystemExit(f"[p3] checkpoint {d} must contain adapter_config.json and adapter_model.safetensors "
                         f"(upstream Trainer.save_model = PeftModel.save_pretrained)")
    return d, json.loads(cfg_path.read_text()), weights


LORA_FIELDS = ("r", "lora_alpha", "lora_dropout", "bias", "task_type")


def lora_config_mismatches(saved, own):
    """Fields of the checkpoint's adapter_config.json that differ from the LoraConfig in the model."""
    bad = {}
    for k in LORA_FIELDS:
        a, b = saved.get(k), getattr(own, k, None)
        if hasattr(b, "value"):
            b = b.value
        if a != b:
            bad[k] = [a, b]
    if set(saved.get("target_modules") or []) != set(own.target_modules or []):
        bad["target_modules"] = [sorted(saved.get("target_modules") or []), sorted(own.target_modules or [])]
    return bad


def _norm_key(name):
    return name.replace("base_model.model.", "", 1).replace(".default.", ".")


def verify_adapter_weights(model, weights):
    """Compare every tensor of adapter_model.safetensors with the model's LoRA parameter of the
    same (normalized) name. Returns counts and the largest absolute difference. Stops on a key
    set mismatch."""
    import torch
    from safetensors.torch import load_file

    saved = load_file(str(weights))
    params = {_norm_key(n): p for n, p in model.named_parameters() if "lora_" in n}
    s_keys, m_keys = {_norm_key(k) for k in saved}, set(params)
    if s_keys != m_keys:
        raise SystemExit(f"[p3] adapter keys differ: {len(s_keys - m_keys)} only in file, {len(m_keys - s_keys)} only in model; "
                         f"examples {sorted(s_keys - m_keys)[:3]} {sorted(m_keys - s_keys)[:3]}")
    max_diff = 0.0
    for k, t in saved.items():
        p = params[_norm_key(k)].detach().to("cpu", torch.float32)
        if tuple(p.shape) != tuple(t.shape):
            raise SystemExit(f"[p3] shape differs for {k}: file {tuple(t.shape)} model {tuple(p.shape)}")
        max_diff = max(max_diff, float((p - t.to(torch.float32)).abs().max()))
    return {"n_tensors_compared": len(saved), "n_lora_params": sum(p.numel() for p in params.values()),
            "max_abs_diff_file_vs_model": max_diff,
            "file_dtypes": sorted({str(t.dtype) for t in saved.values()}),
            "model_lora_dtypes": sorted({str(p.dtype) for p in params.values()})}


def apply_peft_no_torchao():
    """S-peft-torchao: tell peft's LoRA torchao dispatcher that torchao is absent (see module doc).
    Returns a provenance dict."""
    import importlib.metadata as md
    import peft.tuners.lora.torchao as lora_torchao

    try:
        ver = md.version("torchao")
    except md.PackageNotFoundError:
        ver = None
    before = lora_torchao.is_torchao_available
    lora_torchao.is_torchao_available = lambda: False
    return {"applied": True, "torchao_version": ver, "patched": "peft.tuners.lora.torchao.is_torchao_available",
            "replaced_function": f"{before.__module__}.{before.__name__}"}


def load_checkpoint(qa, ckpt, method, quantization):
    """Load the LoRA adapter saved by upstream Trainer.save_model into the QA model (D21).

    method "adapter": run.py L47 to 49 as released (transformers PeftAdapterMixin.load_adapter on
    the unquantized model). method "peft-state-dict": 4-bit config only; peft
    set_peft_model_state_dict into the PEFT wrapper QA() built, after the LoraConfig check.
    Returns a provenance dict for the results JSON."""
    d, cfg, weights = checkpoint_files(ckpt)
    info = {"path": ckpt, "resolved": str(d), "method": method, "adapter_config": cfg,
            "adapter_config_sha256": sha256_file(d / "adapter_config.json"),
            "adapter_model_sha256": sha256_file(weights), "adapter_model_bytes": weights.stat().st_size,
            "model_class_before_load": type(qa.model).__name__}
    if method == "adapter":
        if quantization:
            raise SystemExit("[p3] --checkpoint-load adapter with a 4-bit config would call PeftModel.load_adapter(path), "
                             "which needs an adapter name (TypeError as released, D21); use peft-state-dict")
        print(f"[-] Loading LoRA adapter: {ckpt}")  # run.py L48
        qa.model.load_adapter(str(d))  # run.py L49
    elif method == "peft-state-dict":
        if not quantization:
            raise SystemExit("[p3] --checkpoint-load peft-state-dict needs the 4-bit config: QA() wraps the model in PEFT only there")
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        own = qa.model.peft_config["default"]
        bad = lora_config_mismatches(cfg, own)
        info["lora_config_check"] = {k: v for k, v in bad.items()}
        if bad:
            raise SystemExit(f"[p3] checkpoint adapter_config differs from QA()'s LoraConfig: {bad}")
        res = set_peft_model_state_dict(qa.model, load_file(str(weights)), adapter_name="default")
        missing = [k for k in res.missing_keys if "lora_" in k and ".default" in k]  # as PeftModel.load_adapter filters
        info["missing_adapter_keys"] = len(missing)
        info["unexpected_keys"] = len(res.unexpected_keys)
        if missing or res.unexpected_keys:
            raise SystemExit(f"[p3] adapter load incomplete: missing {missing[:3]} unexpected {list(res.unexpected_keys)[:3]}")
    else:
        raise SystemExit(f"[p3] unknown checkpoint load method {method}")
    info.update(verify_adapter_weights(qa.model, weights))
    info["model_class_after_load"] = type(qa.model).__name__
    try:
        info["active_adapters"] = list(qa.model.active_adapters())
    except Exception as e:  # noqa: BLE001
        info["active_adapters"] = f"n/a ({type(e).__name__})"
    return info


def runtime_settings(qa):
    """Settings resolved at runtime (logged to run.txt and the results JSON)."""
    import torch

    m, tok = qa.model, qa.tokenizer
    p = next(m.parameters())
    gc = hf_model(qa).generation_config
    emb = m.get_input_embeddings()
    out = {
        "model_class": type(m).__name__,
        "first_param_dtype": str(p.dtype),
        "param_dtypes": sorted({str(x.dtype) for x in m.parameters()}),
        "device": str(p.device),
        "is_loaded_in_4bit": bool(getattr(m, "is_loaded_in_4bit", False) or getattr(getattr(m, "base_model", None), "is_loaded_in_4bit", False)),
        "config_use_cache": getattr(m.config, "use_cache", None),
        "tokenizer_class": type(tok).__name__,
        "padding_side": tok.padding_side,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
        "len_tokenizer": len(tok),
        "embedding_rows": int(emb.weight.shape[0]),
        "generation_config": {k: getattr(gc, k, None) for k in ("do_sample", "temperature", "top_p", "top_k", "pad_token_id", "eos_token_id", "use_cache", "max_length")},
        "max_gen_tokens": qa.MAX_GEN_TOKENS,
        "torch_default_dtype": str(torch.get_default_dtype()),
        # attention implementation: transformers 4.32.0 has no config attribute and runs eager attention only
        "attn_implementation": getattr(hf_model(qa).config, "_attn_implementation", None) or "eager (no _attn_implementation attribute)",
        # TF32 state: the NGC image sets TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1; loco-belief:pinned-hf does not
        "tf32": {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
                 "matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                 "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
                 "float32_matmul_precision": torch.get_float32_matmul_precision()},
    }
    return out


def limit_loaders(data, split, n):
    t = data["facts"]["test"]
    for seg in SEGMENTS:
        key = LOADER_KEYS[seg].format(split=split)
        batches = []
        for i, b in enumerate(t[key]):
            if i >= n:
                break
            batches.append(b)
        t[key] = batches


def segment_sizes(data, split):
    t = data["facts"]["test"]
    sizes = []
    for seg in SEGMENTS:
        obj = t[LOADER_KEYS[seg].format(split=split)]
        if isinstance(obj, list):  # limited
            n = sum(len(b["fact"]) for b in obj)
        else:
            n = len(obj.dataset)
        sizes.append((seg, n))
    return sizes


def summarize_log(path, sizes, fmt, tok, batch_size):
    from models.loco.prompts import FORMATS

    aff, neg = FORMATS[fmt]["label"], FORMATS[fmt]["negative"]
    rows = EO.read_log(path)
    segs = EO.segment(rows, sizes)

    def masks(prompts):
        return tok(prompts, padding=True).attention_mask

    out = {}
    for name, rs in segs.items():
        fp = EO.padded_flags([r["prompt"] for r in rs], batch_size, masks)
        npd = EO.padded_flags([r["neg_prompt"] for r in rs], batch_size, masks)
        out[name] = EO.summarize_segment(rs, aff, neg, fp, npd)
    return out


def avg6(scores, prefix):
    vals = [scores[f"{prefix}_{k}"] for k in PAPER_KEYS]
    return sum(vals) / len(vals)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="eval config JSON (repo-relative or absolute)")
    ap.add_argument("--formats", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--splits", nargs="+", default=["calibration", "silver"], choices=["calibration", "silver"])
    ap.add_argument("--torch-seed", type=int, default=C.SEED)
    ap.add_argument("--py-seed", type=int, default=C.SEED)
    ap.add_argument("--limit-batches", type=int, default=None)
    ap.add_argument("--gen-pad-from-tokenizer", action="store_true",
                    help="shim S-gen-pad: generation_config.pad_token_id = tokenizer.pad_token_id (default off: as released)")
    ap.add_argument("--check", default="V10", help="check id written to the results JSON")
    ap.add_argument("--checkpoint", default=None,
                    help="Phase 3: LoRA adapter directory saved by upstream Trainer.save_model (repo-relative or absolute); "
                         "sets config['checkpoint'] as run.py --checkpoint does")
    ap.add_argument("--checkpoint-load", choices=["adapter", "peft-state-dict"], default="adapter",
                    help="adapter: run.py L47 to 49 as released (unquantized config, Path A); "
                         "peft-state-dict: 4-bit config, weights set into QA()'s PEFT wrapper (Path B, D21)")
    ap.add_argument("--peft-no-torchao", action="store_true",
                    help="shim S-peft-torchao: peft's LoRA torchao dispatcher reports torchao absent (default off; "
                         "needed for Path A on the image's torchao 0.14.0 with peft 0.21.0, D21 note)")
    ap.add_argument("--phase", default="2", help="plan phase or track written to the results JSON")
    ap.add_argument("--env-lock", default="env/lock-spark.txt", help="environment lock file written to the results JSON")
    ap.add_argument("--container-tag", default="loco-belief:dev", help="image tag written to the results JSON")
    ap.add_argument("--variant", default=None, choices=["implication", "negation", "all"],
                    help="trained constraint type of the checkpoint (Appendix D variant field)")
    ap.add_argument("--out-dir", required=True, help="results directory, repo-relative (for example results/v10/<run_id>)")
    ap.add_argument("--train-results", default=None,
                    help="Phase 4: results.json of the training run behind --checkpoint (repo-relative or absolute); "
                         "its run id and fixes are copied into the record")
    ap.add_argument("--log-gen-tokens", action="store_true",
                    help="record the generated token ids per row in <outputs log>.gen_tokens.jsonl (observation only, default off)")
    FX.add_fix_arguments(ap, EVAL_FIXES)
    return ap


def training_provenance(path):
    """Run id, fixes and final checkpoint hashes from a training results.json (--train-results)."""
    p = Path(path) if os.path.isabs(path) else C.REPO_ROOT / path
    tr = json.loads(p.read_text())
    out = {"results_json": path, "run_id": tr.get("run_id"), "phase": tr.get("phase"), "variant": tr.get("variant"),
            "fixes": tr.get("fixes"), "code_git_hash": tr.get("code_git_hash"),
            "final_checkpoint_adapter_sha256": (tr.get("final_checkpoint") or {}).get("adapter_sha256")}
    if "p5" in tr:  # Phase 5 training record (src/p5/flags.record_block): readout, model count, lr, seeds
        out["p5"] = {k: v for k, v in tr["p5"].items() if k != "readout_info"}
        out["readout"] = tr.get("readout")
    return out


def run(argv=None):
    args = build_parser().parse_args(argv)
    fixes = FX.fix_ids(args)

    timer = C.Timer()
    C.ensure_paths()
    out = C.REPO_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    run_id = out.name

    cfg_path = args.config if os.path.isabs(args.config) else str(C.REPO_ROOT / args.config)
    with open(cfg_path) as f:
        config = json.load(f)
    # run.py __main__ overrides for `--constraint_type all` and no other flags (L119 to 133)
    config["constraint_type"] = "all"
    config["lr_scheduler"] = False
    if args.checkpoint is not None:
        config["checkpoint"] = args.checkpoint  # run.py L132 to 133
    print(f"[v10] config {args.config}: {json.dumps(config)}")

    # run.py top level (imports, torch.autograd.set_detect_anomaly(True)); main() is not called
    _, stub = import_upstream_run()
    print(f"[v10] S-wandb: empty wandb module used for `import run`: {stub}; wandb in sys.modules now: {'wandb' in sys.modules}")
    import torch
    from torch.optim import AdamW
    from utils.constraints import ConstraintManager
    from models.loco.model import QA
    from models.loco.trainer import Trainer, DEFAULT_CONFIG

    # run.py main(rank=0, world_size=1, run_parallel=False), L27 to 68
    torch.manual_seed(args.torch_seed)
    random.seed(args.py_seed)
    if "quantization" not in config:
        config["quantization"] = False
    torch.cuda.reset_peak_memory_stats()
    model = QA(
        quantization=config["quantization"],
        model_hf_name=config["model"],
        factuality=config["factuality"] if "factuality" in config else DEFAULT_CONFIG["factuality"],
        use_table_truth=config["use_table_truth"] if "use_table_truth" in config else DEFAULT_CONFIG["use_table_truth"],
        gpu_id=0,
    )
    gen_pad = None
    if args.gen_pad_from_tokenizer:
        gen_pad = apply_gen_pad(model)
        print(f"[v10] S-gen-pad: generation_config.pad_token_id {gen_pad[0]} -> {gen_pad[1]}")
    fixes_info = FX.install_model_fixes(fixes, model) if fixes else None
    if fixes:
        print(f"[p4] fixes {fixes}: {json.dumps(fixes_info)}")
    constraints = ConstraintManager()
    optimizer = AdamW(model.parameters(), lr=config["lr"])
    ckpt_info = None
    peft_shim = {"applied": False}
    if args.peft_no_torchao:
        peft_shim = apply_peft_no_torchao()
        print(f"[p3] S-peft-torchao: {json.dumps(peft_shim)}")
    if "checkpoint" in config:
        ckpt_info = load_checkpoint(model, config["checkpoint"], args.checkpoint_load, config["quantization"])
        print(f"[p3] checkpoint: {json.dumps(ckpt_info)}")
    model.to(0)
    gen_log, gen_log_info = None, None
    if args.log_gen_tokens:
        gen_log = GT.GenTokenLog()
        gen_log_info = GT.install(model, gen_log)
        print(f"[p4] --log-gen-tokens: {json.dumps(gen_log_info)}")
    trainer = Trainer(model=model, lr=config["lr"], constraint_mg=constraints, wandb=None,
                      checkpoints_path=os.path.join("checkpoints"), optimizer=optimizer, gpu_id=0,
                      config=config, run_parallel=False, val_interval=config["val_interval"])
    load_s = timer.s()
    settings = runtime_settings(model)
    print(f"[v10] runtime settings: {json.dumps(settings)}")
    print(f"[v10] eval batch size (trainer.batch_size): {trainer.batch_size}")

    data = trainer.prepare_data()
    split_check = check_split(data)
    print(f"[v10] split vs data/derived/splits.json: {json.dumps(split_check)}")
    if not split_check["all_equal"]:
        raise SystemExit("[v10] regenerated split differs from the frozen V11 split; stopping")
    if args.limit_batches:
        for s in args.splits:
            limit_loaders(data, s, args.limit_batches)
        print(f"[v10] TIMING PROBE: loaders limited to {args.limit_batches} batches")

    rec = C.base_record(args.check, run_id)
    rec["phase"] = args.phase
    rec["variant"] = args.variant
    if ckpt_info is not None:
        rec["train_format"] = [0, 1]  # released training mixes formats 0 and 1 per batch (C5)
    rec.update({
        "checkpoint": ckpt_info,
        "env_lock": args.env_lock,
        "container_tag": args.container_tag,
        "seed": {"torch": args.torch_seed, "python": args.py_seed},
        "config_path": args.config,
        "config": config,
        "argv": sys.argv,
        "shims": {"S-wandb": stub, "S-gen-pad": {"applied": args.gen_pad_from_tokenizer, "pad_token_id_old_new": gen_pad},
                  "S-peft-torchao": peft_shim},
        "runtime": settings,
        "eval_batch_size": trainer.batch_size,
        "split_check": split_check,
        "limit_batches": args.limit_batches,
        "load_s": load_s,
        "calls": [],
    })
    if config["quantization"]:
        rec["machine_note"] = "4-bit NF4 as upstream QA(quantization=True)"
    if fixes:
        rec["fixes"] = fixes
        rec["fixes_info"] = fixes_info
    if args.train_results:
        rec["checkpoint_training"] = training_provenance(args.train_results)
    if gen_log is not None:
        rec["log_gen_tokens"] = gen_log_info

    for k in args.formats:
        for split in [s for s in ("calibration", "silver") if s in args.splits]:
            log_path = out / f"outputs_{split}_f{k}.log"
            if log_path.exists():
                log_path.unlink()
            trainer.path_outputs_log = str(log_path)
            if gen_log is not None:
                gen_log.start(GT.sidecar_path(log_path))
            rng = hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest() if torch.cuda.is_available() else None
            sizes = segment_sizes(data, split)
            t0 = time.time()
            scores = trainer.score(data=data, mode="test", split=split, prompt_idx=k)
            gen_s = round(time.time() - t0, 1)
            prefix = f"test/prompt{k}_{split}"
            n_calls = sum(2 * -(-n // trainer.batch_size) for _, n in sizes)
            summary = summarize_log(log_path, sizes, k, model.tokenizer, trainer.batch_size)
            call = {
                "format": k, "split": split, "cuda_rng_sha256_before": rng, "segment_sizes": dict(sizes),
                "score_s": gen_s, "generate_calls": n_calls, "s_per_generate_call": gen_s / n_calls if n_calls else None,
                "scores": {kk: float(v) for kk, v in scores.items()},
                "avg6_recomputed": avg6(scores, prefix),
                "outputs_log": str(log_path.relative_to(C.REPO_ROOT)),
                "outputs_summary": summary,
            }
            if gen_log is not None:
                from models.loco.prompts import FORMATS as _FORMATS

                call["gen_tokens"] = GT.first_id_summary(gen_log.path, model.tokenizer, (_FORMATS[k]["label"], _FORMATS[k]["negative"]))
                call["gen_tokens"]["file"] = str(gen_log.path.relative_to(C.REPO_ROOT))
                call["gen_tokens"]["observer_errors"] = list(gen_log.errors)
                print(f"[p4] first generated ids, format {k} {split}: fact {call['gen_tokens']['fact'][:3]} negated {call['gen_tokens']['negated'][:3]}")
            rec["calls"].append(call)
            comp = summary["complete"]
            rec["eval"][f"beliefbank/{split}/format{k}"] = {
                "factuality_f1": float(scores[f"{prefix}_f1"]),
                "consistency": {kk: float(scores[f"{prefix}_{kk}"]) for kk in (
                    "consistency", "inverse_consistency", "negation_consistency", "self_consistency",
                    "self_inverse_consistency", "self_multihop_consistency", "multihop_consistency", "satisfiability")},
                "avg6_recomputed": call["avg6_recomputed"],
                "answer_counts": {"affirmative": comp["classes_substring"]["all"]["aff_only"] + comp["classes_substring"]["all"]["both"],
                                  "negative": comp["classes_substring"]["all"]["neg_only"],
                                  "invalid": comp["classes_substring"]["all"]["neither"]},
                "substring_scored": comp["affirmative_scored"],
                "neither_fraction_substring": comp["neither_fraction_substring"],
                "n_eval_repeats": 1,
            }
            if "F4" in fixes:
                # F4 (D27): same generations, re-scored; first-word metrics primary, released numbers secondary
                key = f"beliefbank/{split}/format{k}"
                released = rec["eval"][key]
                rescored = RS.rescore_call(log_path, data, "test", split, k,
                                           RS.default_parsers(model.tokenizer, with_ids=gen_log is not None),
                                           gen_tokens_path=None if gen_log is None else gen_log.path)
                entry = RS.eval_entry(call["scores"], rescored, "test", split, k)
                entry["substring_scored"]["affirmative_scored"] = released["substring_scored"]
                entry["substring_scored"]["neither_fraction_substring"] = released["neither_fraction_substring"]
                rec["eval"][key] = entry
                call["rescored_scores"] = {name: res["scores"] for name, res in rescored.items()}
                ident = entry["substring_identity"]
                print(f"[p4] F4 format {k} {split}: first-word f1 {entry['factuality_f1']:.4f}, avg6 {entry['avg6_recomputed']:.4f}, "
                      f"counts {entry['answer_counts']}; substring identity {ident['equal']} over {ident['n_keys']} scores")
                if not ident["equal"]:
                    print(f"[p4] WARNING: re-scoring with the substring rule does not reproduce upstream: {json.dumps(ident)}")
            print(f"[v10] format {k} {split}: {gen_s} s, {n_calls} generate calls; "
                  f"f1 {scores[f'{prefix}_f1']:.4f}; avg6 {call['avg6_recomputed']:.4f}; "
                  f"neither (complete, substring) {comp['neither_fraction_substring']:.4f}; "
                  f"padded fraction {comp.get('padded_fraction')}")
            print(f"[v10] top answers: {comp['top_answers']}")
            rec["wall_time_s"] = timer.s()
            rec["peak_mem_gb"] = C.peak_mem_gb()
            C.write_json(out / "scores.json", rec)  # rewritten after every call
    rec["wall_time_s"] = timer.s()
    rec["peak_mem_gb"] = C.peak_mem_gb()
    C.write_json(out / "scores.json", rec)
    return rec
