"""Phase 4 tests for the generation fixes F3 (left padding) and F7 (generation pad id), and for the
EntailmentBank runner's Phase 4 edits. CPU only, no model."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fixes as FX  # noqa: E402

_spec = importlib.util.spec_from_file_location("eb_ckpt_p4", ROOT / "scripts/p3/run_eval_entailmentbank_ckpt.py")
EB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EB)


class StubQA:
    """Stands in for upstream QA: infer_fact records the padding side it ran under."""

    def __init__(self, fail=False):
        self.tokenizer = SimpleNamespace(padding_side="right", pad_token_id=2)
        self.model = SimpleNamespace(generation_config=SimpleNamespace(pad_token_id=32000))
        self.seen = []
        self.fail = fail

    def infer_fact(self, quests):
        self.seen.append((list(quests), self.tokenizer.padding_side))
        if self.fail:
            raise RuntimeError("generate failed")
        return [q + " true" for q in quests]


# ---- F7 ---------------------------------------------------------------------------------------------

def test_f7_sets_the_generation_pad_id_from_the_tokenizer():
    qa = StubQA()
    info = FX.module("F7").install(qa)
    assert qa.model.generation_config.pad_token_id == 2
    assert info["generation_config.pad_token_id_old_new"] == [32000, 2] and info["tokenizer_pad_token_id"] == 2
    assert FX.install_model_fixes(["F7"], qa)["F7"]["generation_config.pad_token_id_old_new"] == [2, 2]  # idempotent


def test_eb_runner_fix_f7_is_the_gen_pad_edit(capsys):
    EB.main(["--print-patch", "--fix-f7"])
    assert capsys.readouterr().out == EB.unified_patch("released", True) == (ROOT / "patches/p3_eval_entailmentbank_ckpt.diff").read_text()
    EB.main(["--print-patch"])
    assert capsys.readouterr().out == EB.unified_patch("released", False)


# ---- F3 ---------------------------------------------------------------------------------------------

def test_f3_pads_left_during_the_call_and_restores_the_side():
    qa = StubQA()
    info = FX.module("F3").install(qa)
    out = qa.infer_fact(["q1", "q2"])
    assert out == ["q1 true", "q2 true"]  # the upstream method's result, unchanged
    assert qa.seen == [(["q1", "q2"], "left")]
    assert qa.tokenizer.padding_side == "right"
    assert info["padding_side_during_generate"] == "left" and info["padding_side_otherwise"] == "right"


def test_f3_restores_the_side_when_generate_raises():
    qa = StubQA(fail=True)
    FX.module("F3").install(qa)
    with pytest.raises(RuntimeError):
        qa.infer_fact(["q"])
    assert qa.seen == [(["q"], "left")] and qa.tokenizer.padding_side == "right"


def test_f3_install_is_idempotent_and_default_is_off():
    qa = StubQA()
    assert qa.infer_fact(["q"]) == ["q true"] and qa.seen[-1][1] == "right"  # not installed: as released
    FX.module("F3").install(qa)
    assert FX.module("F3").install(qa).get("already_installed") is True
    qa.infer_fact(["q"])
    assert qa.seen[-1] == (["q"], "left") and len(qa.seen) == 2  # one upstream call per call, not two


UPSTREAM = EB.UPSTREAM.read_text()


def test_eb_left_pad_edit_changes_exactly_the_padding_line():
    assert UPSTREAM.count(EB.PADDING_RIGHT) == 1 and EB.PADDING_LEFT not in UPSTREAM
    base = EB.patched_source("released", gen_pad=True).splitlines()
    left = EB.patched_source("released", gen_pad=True, left_pad=True).splitlines()
    changed = [(a, b) for a, b in zip(base, left) if a != b]
    assert len(base) == len(left) and changed == [(EB.PADDING_RIGHT.rstrip("\n"), EB.PADDING_LEFT.rstrip("\n"))]
    assert EB.PADDING_LEFT not in EB.patched_source("released", gen_pad=True)  # default off
    compile(EB.patched_source("ours", gen_pad=True, left_pad=True), "eb", "exec")


def test_eb_left_pad_patch_file_matches_the_in_memory_edit(capsys):
    stored = (ROOT / "patches/p4_eval_entailmentbank_left_pad.diff").read_text()
    assert stored == EB.unified_patch("released", True, left_pad=True)
    EB.main(["--print-patch", "--fix-f3", "--fix-f7"])
    assert capsys.readouterr().out == stored
    # the Phase 3 patch files are unchanged by the new argument
    assert (ROOT / "patches/p3_eval_entailmentbank_ckpt.diff").read_text() == EB.unified_patch("released", True)
    assert (ROOT / "patches/p3_eval_entailmentbank_ours_yesno.diff").read_text() == EB.unified_patch("ours", True)
