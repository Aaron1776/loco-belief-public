"""Where does the released-eval process lose its UTF-8 locale? (PA.2 follow-up, D24 amendment of 2026-10-29)

Probe job 35023450 wrote its outputs log in ASCII although the job shell and a bare Python in the same job
report UTF-8. This prints the locale variables, then Python's preferred encoding and LC_CTYPE after each
import on the driver's path (the upstream modules, wandb, upstream run.py, our driver module). No GPU.

  sbatch --account=ucb-general scripts/pin_alpine/acompile.sbatch activate \
      scripts/upstream_env.sh python "$PWD/scripts/pin_alpine/locale_probe.py"
"""
import locale
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))


def show(tag):
    print(f"[loc] {tag}: preferred={locale.getpreferredencoding(False)} LC_CTYPE={locale.setlocale(locale.LC_CTYPE)} "
          f"utf8_mode={sys.flags.utf8_mode}", flush=True)


print("[loc] env:", {k: v for k, v in os.environ.items() if k.startswith(("LC_", "LANG", "PYTHONIO", "PYTHONUTF"))},
      flush=True)
show("start")
for m in ("torch", "transformers", "utils.constraints", "models.loco.model", "models.loco.trainer", "wandb", "run",
          "src.diagnostics.released_eval"):
    try:
        __import__(m)
        show(f"after import {m}")
    except Exception as e:  # noqa: BLE001
        print(f"[loc] import {m} failed: {e!r}", flush=True)
