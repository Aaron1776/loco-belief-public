"""Phase 3 (3.2) entry point: released training (see src/p3/train_released.py).

Run via scripts/upstream_env.sh with an absolute script path, for example
  scripts/upstream_env.sh python /workspace/scripts/p3/train_released.py \
      --config configs/repro/train_llama2_7b_implication.json --gen-pad-from-tokenizer
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.p3.train_released import run  # noqa: E402

if __name__ == "__main__":
    run()
