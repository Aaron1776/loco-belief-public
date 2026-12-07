"""V11 random-state probe entry point. Run via scripts/upstream_env.sh with an absolute path."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics.rng_probe import run  # noqa: E402

if __name__ == "__main__":
    run()
