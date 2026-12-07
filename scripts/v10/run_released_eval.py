"""V10 / V8 entry point: released BeliefBank evaluation (see src/diagnostics/released_eval.py).

Run via scripts/upstream_env.sh with an absolute script path, for example
  scripts/upstream_env.sh python /workspace/scripts/v10/run_released_eval.py \
      --config configs/v10/eval_llama2_7b_zeroshot.json --formats 0 --out-dir results/v10/<run_id>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics.released_eval import run  # noqa: E402

if __name__ == "__main__":
    run()
