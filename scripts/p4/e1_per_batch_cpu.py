"""CPU check: E1-pattern constraints in the calibration training set and per batch of one shuffled
pass (src/p4/observe.py counts them on the arguments the trainer passes to sl()).

Builds the data as the drivers do (random.seed(1337), torch.manual_seed(1337), upstream
prepare_data() on a stand-in object) and iterates the training loader once. The generator state
is not the one of a training run (no model is built), so the batches are a shuffled pass, not the
run's batches. Run through scripts/upstream_env.sh:
  scripts/upstream_env.sh python /workspace/scripts/p4/e1_per_batch_cpu.py
"""
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.diagnostics import common as C  # noqa: E402
from src.p4 import observe as OB  # noqa: E402


def main():
    import torch

    C.ensure_paths()
    from models.loco.trainer import Trainer

    random.seed(C.SEED)
    torch.manual_seed(C.SEED)
    data = Trainer.prepare_data(SimpleNamespace(model_net=SimpleNamespace(get_model_type=lambda: "decoder"), batch_size=64, run_parallel=False))
    ds = data["constraints"]["train"].dataset
    total = sum(OB.is_e1_pattern((int(s["s_antecedent"]), int(s["s_consequent"])), (int(s["g_antecedent"]), int(s["g_consequent"]))) for s in ds.samples)
    counts = []
    for b in data["constraints"]["train"]:
        symbols = torch.stack((b["s_antecedent"], b["s_consequent"]), dim=1)
        facts = list(zip(b["g_antecedent"].tolist(), b["g_consequent"].tolist()))
        counts.append(OB.e1_pattern_count(symbols, facts, "implication"))
    print(f"training constraints {len(ds)}; E1-pattern constraints {total}")
    print(f"batches {len(counts)}; sum of per-batch counts {sum(counts)}; batches with a count above 0: {[(i, c) for i, c in enumerate(counts) if c]}")


if __name__ == "__main__":
    main()
