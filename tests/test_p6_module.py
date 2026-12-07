"""6.4 addition: BOT locality module of probes (scripts/p6/hermit_module_check.py).

The sample rebuild is pure Python; the module test needs Java and the pinned robot.jar (container
loco-p6onto): on the toy fixture, the BOT module for the probe classes and the classes they mention
gives the same unsatisfiable probes as the full toy, under ELK and HermiT."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ontology import robot  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "p6"


def _load():
    spec = importlib.util.spec_from_file_location("p6_hermit_module_check", ROOT / "scripts/p6/hermit_module_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sample_probes_numbering():
    mod = _load()
    st = [{"statement_id": f"s{i}", "kind": "disjoint" if i == 3 else "subclass", "label": "false" if i in (1, 4) else "true",
           "x": f"x{i}", "y": f"y{i}"} for i in range(1, 7)]
    hs, pmap = mod.sample_probes(st, hermit_n=3)
    kinds = [p[1] for p in hs]
    assert kinds.count("C") == 2 and len(hs) == 5  # 3 sampled non-control probes plus the 2 controls there are
    assert {pmap[p[0]] for p in hs if p[1] == "C"} == {"s1", "s4"}
    assert pmap["F00001"] == "s1" and pmap["S00002"] == "s2" and pmap["D00003"] == "s3"
    assert hs == mod.sample_probes(st, hermit_n=3)[0]  # deterministic


@pytest.mark.skipif(not robot.available(), reason="needs java and the pinned robot.jar (container loco-p6onto)")
def test_bot_module_keeps_probe_results(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("\n".join([f"http://example.org/probe/PRB_{i}" for i in (1, 2, 3)]
                               + [f"http://example.org/toy/TOY_{n:04d}" for n in (4, 5, 7, 9, 10)]) + "\n")
    module = tmp_path / "module.owl"
    rec = robot.run(["merge", "--input", str(FIX / "toy.owl"), "--input", str(FIX / "toy_probes.owl"), "extract",
                     "--method", "BOT", "--term-file", str(seeds), "--output", str(module)], check=False)
    assert rec["exit"] == 0
    for reasoner in ("ELK", "HermiT"):
        lst = tmp_path / f"unsat_{reasoner}.txt"
        rec = robot.run(["explain", "--input", str(module), "--reasoner", reasoner, "--mode", "unsatisfiability",
                         "--unsatisfiable", "list", "--explanation", str(lst)], check=False)
        assert rec["exit"] == 0
        assert sorted(lst.read_text().split()) == ["http://example.org/probe/PRB_1", "http://example.org/probe/PRB_2"]
