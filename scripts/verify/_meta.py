"""Run metadata and output helpers for Phase 2 verification scripts.

Scripts are run through scripts/upstream_env.sh, which sets LOCO_REPO_ROOT.
Fills the Appendix D header fields that apply to a check without training or
evaluation; fields that do not apply are null and listed in "not_applicable".
"""
import datetime
import json
import os
import platform
import resource
import subprocess
import sys
import time

UPSTREAM_PINNED = "e3fe10231a7a80308a4924050fb9c5eb6608f4fe"
NOT_APPLICABLE = ["variant", "readout", "fixes", "train_format", "config_path", "eval"]


def repo_root():
    root = os.environ.get("LOCO_REPO_ROOT")
    if not root:
        sys.exit("LOCO_REPO_ROOT not set: run through scripts/upstream_env.sh")
    return root


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class Run:
    """Collects metadata, tees stdout to a log file, writes the results JSON once."""

    def __init__(self, check, phase="2", seed=1337, out_subdir=None, run_id=None):
        self.root = repo_root()
        self.check = check
        self.run_id = run_id or f"{check}_{utc_stamp()}"
        self.out_dir = os.path.join(self.root, "results", out_subdir or check)
        os.makedirs(self.out_dir, exist_ok=True)
        self.json_path = os.path.join(self.out_dir, f"{self.run_id}.json")
        self.log_path = os.path.join(self.out_dir, f"{self.run_id}.txt")
        for p in (self.json_path, self.log_path):
            if os.path.exists(p):
                sys.exit(f"refusing to overwrite {p} (plan section 12: never overwrite results)")
        self.t0 = time.time()
        upstream = os.path.join(self.root, "third_party", "loco-llm")
        dirty = _git("-C", self.root, "status", "--porcelain", "--untracked-files=no")
        self.header = {
            "run_id": self.run_id,
            "phase": phase,
            "check": check,
            "variant": None,
            "readout": None,
            "fixes": [],
            "train_format": None,
            "seed": seed,
            "config_path": None,
            "code_git_hash": _git("-C", self.root, "rev-parse", "HEAD"),
            "code_git_dirty": bool(dirty) if dirty is not None else None,
            "upstream_commit": _git("-C", upstream, "rev-parse", "HEAD"),
            "upstream_commit_expected": UPSTREAM_PINNED,
            "env_lock": "env/lock-spark.txt",
            "machine": "dgx-spark" if platform.machine() == "aarch64" else platform.node(),
            "host": platform.node(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "data_dir": os.environ.get("LOCO_DATA_DIR"),
            "env": {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE")},
            "not_applicable": NOT_APPLICABLE,
        }
        self._log = open(self.log_path, "w")
        self._stdout = sys.stdout
        sys.stdout = self

    # stdout tee
    def write(self, s):
        self._stdout.write(s)
        self._log.write(s)

    def flush(self):
        self._stdout.flush()
        self._log.flush()

    def finish(self, body):
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
        out = dict(self.header)
        out["wall_time_s"] = round(time.time() - self.t0, 3)
        out["peak_mem_gb"] = round(peak_kb / 1024 / 1024, 3)
        out["peak_mem_note"] = "process max RSS (ru_maxrss), CPU only"
        out.update(body)
        with open(self.json_path, "w") as f:
            json.dump(out, f, indent=2, sort_keys=False)
            f.write("\n")
        print(f"[meta] wrote {os.path.relpath(self.json_path, self.root)}")
        print(f"[meta] wrote {os.path.relpath(self.log_path, self.root)}")
        sys.stdout = self._stdout
        self._log.close()
        return out
