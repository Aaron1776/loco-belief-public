"""D41 chain (scripts/p7/run_seed2_chain.sh, PRINT_ONLY=1) and its pass check (scripts/p7/chain_check.py). CPU only.

The chain: smoke first, then F-IMP training, its checks against Phase 5 run 1 (full rule) and Phase 4 run 2
(Python side), its evaluation and post-processing, then the same for SUPER against Phase 5 run 2 and Phase 4
run 3, then the tables; a commit at every job boundary; the GPU estimates within the 20 h ceiling. The pass
check: pass on the committed seed-1337 F-IMP files, a hard failure on a torch order difference, a soft
failure on a mass part that does not fall.
"""
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def listing():
    env = dict(os.environ, PRINT_ONLY="1")
    return subprocess.run(["bash", str(ROOT / "scripts/p7/run_seed2_chain.sh")], cwd=ROOT, env=env, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def test_chain_order_references_and_budget():
    lines = listing()
    steps = [l.split(":")[0] + ":" + l.split(":")[1].split(" ")[0] for l in lines if l.startswith(("gpu:", "cpu:"))]
    gpu = [s for s in steps if s.startswith("gpu:")]
    assert gpu == ["gpu:smoke", "gpu:train_imp", "gpu:eval_imp", "gpu:train_all", "gpu:eval_all"]
    assert steps.index("cpu:chain_check_implication_mass_1338") < steps.index("gpu:eval_imp") < steps.index("cpu:post_imp") < steps.index("gpu:train_all")
    assert steps[-2:] == ["cpu:compare", "cpu:consistency_s"] and lines[-1] == "chain done"
    est = sum(float(m.group(1)) for l in lines for m in [re.search(r"\(estimate ([0-9.]+) h\)", l)] if m)
    assert est <= 20
    text = "\n".join(lines)
    for name, ref in (("order_implication_mass_1338:", "results/p5/5_implication_published_f01_1338_F123467"),
                      ("order_implication_mass_1338_vs_p4:", "results/p4/4_implication_published_f01_1337_F123467_r2"),
                      ("order_all_mass_1338:", "results/p5/5_all_published_f01_1338_F123467"),
                      ("order_all_mass_1338_vs_p4:", "results/p4/4_all_published_f01_1337_F123467"),
                      ("order_smoke_all_1338:", "results/p5/5_all_published_f01_1338_F123467")):
        line = next(l for l in lines if l.startswith("cpu:" + name))
        assert f"--ref {ref} " in line, name
    assert "--epochs 0" in next(l for l in lines if l.startswith("cpu:order_smoke_implication_1338:"))
    assert "--mass" in next(l for l in lines if l.startswith("cpu:chain_check_all_mass_1338:"))
    assert text.count("commit: ") == 6
    for f in ("results/p7/implication_mass_1338_post_imp.txt", "results/p7/all_mass_1338_post_all.txt", "results/p7/checks/consistency_s_run.txt"):
        assert not (ROOT / f).exists() or (ROOT / f).stat().st_size > 0, f"PRINT_ONLY created the empty file {f}"


def _cc():
    spec = importlib.util.spec_from_file_location("p7_cc", ROOT / "scripts/p7/chain_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RUN = "results/p7/7_implication_renormalized_f01_1337_F123467_LS_M1"
ORDER = "results/p7/checks/order_implication_mass_1337.json"
CK = "results/p7/checks/run_checklist_implication_mass_1337.json"


def test_chain_check_outcomes(tmp_path, monkeypatch):
    cc = _cc()
    if not (ROOT / CK).exists():
        pytest.skip("seed-1337 outputs not present")
    assert cc.check(RUN, ORDER, ORDER, CK, 5, True)["status"] == "pass"
    o = json.loads((ROOT / ORDER).read_text())
    o["same_order"] = False
    o["epochs"][2]["hashes"]["torch_cpu"]["equal"] = False
    bad = tmp_path / "order_bad.json"
    bad.write_text(json.dumps(o))
    assert cc.check(RUN, str(bad), ORDER, CK, 5, True)["status"] == "hard_fail"  # an absolute path overrides REPO
    real = cc._train_parts().run_table

    def flat(run_dir):  # the mass part does not fall
        t = real(run_dir)
        for e in t["epochs"]:
            e["per_slot_mass"] = 0.05
        return t

    tp = cc._train_parts()
    monkeypatch.setattr(tp, "run_table", flat)
    monkeypatch.setattr(cc, "_train_parts", lambda: tp)
    r = cc.check(RUN, ORDER, ORDER, CK, 5, True)
    assert r["status"] == "soft_fail" and r["soft"]["mass"] is False and all(r["hard"].values())
