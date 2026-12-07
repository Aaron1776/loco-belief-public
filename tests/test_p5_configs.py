"""Phase 5 configs (configs/p5/; D30). CPU, no model.

The learning-rate config is the Phase 3 F-IMP config (configs/repro/) with lr 1.5e-4 and nothing
else changed; the 16 evaluation configs are the Phase 3 Path B config with the checkpoint of each
Phase 5 run at epochs 3 and 4, as tests/test_p4_flags.py checks the Phase 4 ones.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TAGS = {
    "implication_pub_1338": "5_implication_published_f01_1338_F123467",
    "all_pub_1338": "5_all_published_f01_1338_F123467",
    "implication_ren_LS_1337": "5_implication_renormalized_f01_1337_F123467_LS",
    "implication_ren_LS_1338": "5_implication_renormalized_f01_1338_F123467_LS",
    "all_ren_LS_1337": "5_all_renormalized_f01_1337_F123467_LS",
    "all_ren_LS_1338": "5_all_renormalized_f01_1338_F123467_LS",
    "implication_ren_EPS_1337": "5_implication_renormalized_f01_1337_F123467_EPS",
    "implication_ren_LS_1337_lr1p5e-4": "5_implication_renormalized_f01_1337_F123467_LS_lr1p5e-4",
}


def load(rel):
    return json.loads((ROOT / rel).read_text())


def test_lr_config_differs_from_the_repro_config_only_in_lr():
    base = load("configs/repro/train_llama2_7b_implication.json")
    lr = load("configs/p5/train_llama2_7b_implication_lr1p5e-4.json")
    assert base["lr"] == 0.0003 and lr["lr"] == 0.00015
    assert {k: v for k, v in lr.items() if k != "lr"} == {k: v for k, v in base.items() if k != "lr"}


def test_p5_eval_configs():
    base = load("configs/p3/eval_llama2_7b_all_4bit.json")
    files = sorted((ROOT / "configs/p5").glob("eval_llama2_7b_*_4bit.json"))
    assert len(files) == 16
    for tag, run_id in TAGS.items():
        variant = run_id.split("_")[1]
        for ep in (3, 4):
            cfg = load(f"configs/p5/eval_llama2_7b_{tag}_ep{ep}_4bit.json")
            assert {k: v for k, v in cfg.items() if k != "checkpoint"} == {k: v for k, v in base.items() if k != "checkpoint"}
            assert cfg["checkpoint"] == f"checkpoints/{run_id}/epoch-{ep}-{variant}_Llama-2-7b-hf"
