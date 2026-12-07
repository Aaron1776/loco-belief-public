"""V6 entry point. Run via scripts/upstream_env.sh with an absolute path (see src/diagnostics/common.py)."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics.padding import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-batches", type=int, default=50, help="batches of 64 constraints for the readout comparison")
    ap.add_argument("--n-gen-batches", type=int, default=10, help="batches for the right vs left padding generation comparison")
    a = ap.parse_args()
    run(n_batches=a.n_batches, n_gen_batches=a.n_gen_batches)
