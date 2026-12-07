"""V7 entry point. Run via scripts/upstream_env.sh with an absolute path (see src/diagnostics/common.py)."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics.label_mass import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N statements (smoke run)")
    a = ap.parse_args()
    run(batch_size=a.batch_size, limit=a.limit)
