"""P5b driver tests (scripts/p5b/run_prob_eval.py; D36 b, d).

Everywhere (synthetic files): the generation-run check accepts matching prompts and sidecar lines and
returns the first generated ids per segment and kind; it raises on a prompt-order difference, on a
sidecar line with the wrong row count and on a missing sidecar line; agreement and statistics from
records. In the container (upstream package and data present; skipped elsewhere): the per-row class
path through src/diagnostics/rescore.py reproduces upstream's recorded scores exactly when it is fed
the substring classes of a recorded Phase 5 call (the identity that shows the scoring path is the
re-scoring path), and the prompt lists equal that call's outputs log and sidecar.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _driver():
    spec = importlib.util.spec_from_file_location("p5b_driver", ROOT / "scripts/p5b/run_prob_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _driver()


def _lists():
    def samples(n):
        return [{"subject": f"s{i}", "predicate": "p", "fact": f"f{i}", "negated_fact": f"g{i}", "belief": i % 2} for i in range(n)]

    return [("complete", [(["P f0", "P f1"], ["P g0", "P g1"]), (["P f2"], ["P g2"])], samples(3)),
            ("antecedents", [(["P a0"], ["P b0"])], samples(1)),
            ("consequents", [(["P c0", "P c1"], ["P d0", "P d1"])], samples(2))]


def _write(tmp, lists, swap=False, side_drop=False, side_short=False):
    log = tmp / "outputs_calibration_f0.log"
    side = tmp / "outputs_calibration_f0.gen_tokens.jsonl"
    lines, sl, nid = [], [], 100
    for _, batches, _ in lists:
        for f, n in batches:
            for a, b in zip(f, n):
                lines.append(repr((a, " x", 0, b, " y", 0)))
            for x in (f, n):
                ids = []
                for _ in x:
                    ids.append([nid, nid + 1])
                    nid += 2
                sl.append(ids)
    if swap:
        lines[0], lines[1] = lines[1], lines[0]
    if side_short:
        sl[0] = sl[0][:-1]
    if side_drop:
        sl = sl[:-1]
    log.write_text("\n".join(lines) + "\n")
    side.write_text("\n".join(json.dumps({"new_ids": x}) for x in sl) + "\n")
    return log, side


@pytest.fixture
def in_repo_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "REPO", tmp_path)
    return tmp_path


def test_check_against_gen_accepts_and_returns_first_ids(in_repo_tmp):
    lists = _lists()
    log, side = _write(in_repo_tmp, lists)
    rows, first, rep = D.check_against_gen(lists, log, side)
    assert rep["rows_checked"] == 6 and rep["sidecar_lines"] == 8 and rep["prompts_equal"] and rep["sidecar_rows_equal"]
    assert [r["prompt"] for r in rows["complete"]] == ["P f0", "P f1", "P f2"]
    # facts of batch 0: 100, 102; negated of batch 0: 104, 106; facts of batch 1: 108 ...
    assert first["complete"]["fact"] == [100, 102, 108] and first["complete"]["negated"] == [104, 106, 110]
    assert first["antecedents"] == {"fact": [112], "negated": [114]}
    assert first["consequents"]["fact"] == [116, 118]


@pytest.mark.parametrize("bad", ["swap", "side_short", "side_drop"])
def test_check_against_gen_raises(in_repo_tmp, bad):
    lists = _lists()
    log, side = _write(in_repo_tmp, lists, **{bad: True})
    with pytest.raises(ValueError):
        D.check_against_gen(lists, log, side)


def test_eval_batch_size_is_upstreams():
    assert D.eval_batch_size({"batch_size": 64, "accumulation_steps": 16}) == 4
    assert D.eval_batch_size({"batch_size": 64, "accumulation_steps": 1}) == 64


def test_agreement_and_stats():
    def rec(pa, ra, am, fid, piece="▁x", mass=0.5):
        return {"pub_aff": pa, "ren_aff": ra, "argmax_id": am, "argmax_piece": piece, "first_gen_id": fid, "pair_mass": mass}

    recs = {"complete": {"fact": [rec(0.1, 0.9, 5, 5), rec(0.2, 0.4, 5, 6), rec(0.3, 0.6, 7, None, "0")],
                         "negated": [rec(0.0, 0.1, 5, 5, mass=0.25)]},
            "antecedents": {"fact": [rec(0.1, 0.1, 1, 1)], "negated": [rec(0.1, 0.1, 1, 2)]}}
    a = D.agreement(recs)
    assert a["by_segment"]["complete"]["fact"] == {"n": 3, "with_first_id": 2, "equal": 1}
    assert a["all_segments"]["fact"] == {"n": 4, "with_first_id": 3, "equal": 2}
    assert a["all_segments"]["negated"] == {"n": 2, "with_first_id": 2, "equal": 1}
    s = D.stats(recs)
    assert s["fact"]["median_pub_aff"] == 0.2 and s["fact"]["median_ren_aff"] == 0.6
    assert s["negated"]["median_ren_aff"] == 0.1
    assert s["fact_and_negated"]["mean_pair_mass"] == (0.5 * 3 + 0.25) / 4
    assert s["top_argmax_fact"][0] == {"id": 5, "piece": "▁x", "count": 2}


# ---- container only ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def upstream_data():
    pytest.importorskip("transformers")
    pytest.importorskip("sklearn")
    try:
        data, split = D._rescore_module().load_data(batch_size=4)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream package or data not available here: {type(e).__name__}")
    return data, split


REF = "results/p5/implication_ren_LS_1337"


@pytest.mark.parametrize("k", [0, 1])
def test_class_path_reproduces_upstream_scores_and_prompts_match(upstream_data, k):
    from models.loco.prompts import FORMATS
    from src.diagnostics import rescore as RS

    data, split = upstream_data
    assert split["all_equal"]
    cfg = json.loads((ROOT / "configs/p5/eval_llama2_7b_implication_ren_LS_1337_ep4_4bit.json").read_text())
    assert D.eval_batch_size(cfg) == 4 == json.loads((ROOT / REF / f"4bit_f{k}_s1337" / "scores.json").read_text())["eval_batch_size"]
    lists = D.prompt_lists(data, k)
    rows, first, rep = D.check_against_gen(lists, *D.gen_paths(REF, k))
    assert rep["rows_checked"] == sum(len(s) for _, _, s in lists)
    aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
    classes = {name: ([RS.substring_parser(r["prompt"], r["answer"], aff, neg) for r in rows[name]],
                      [RS.substring_parser(r["neg_prompt"], r["neg_answer"], aff, neg) for r in rows[name]]) for name, _, _ in lists}
    blk = D.score_classes(data, k, lists, rows, classes)
    rec = json.loads((ROOT / REF / f"4bit_f{k}_s1337" / "scores.json").read_text())
    call = [c for c in rec["calls"] if c["split"] == "calibration" and c["format"] == k][0]
    ident = RS.identity(call["scores"], blk["scores"])
    assert ident["equal"], ident
    assert ident["n_keys"] >= 11
