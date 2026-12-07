"""Phase 4 tests for F4 (plan section 8): the scorer handles the V8 synthetic answers, and the
re-scoring machinery rebuilds upstream's beliefs from an outputs log.

The V8 set is the one scripts/verify/v8_scorer.py ran through upstream postprocess_answers
(verification V8): 20 continuations x formats 0 to 7 x two prefix cases ("exact": the decoded text
starts with the prompt; "trailing_space_dropped", formats 0 to 3: it lacks the prompt's final space,
so upstream's str.replace does not remove the prompt) = 240 rows. Expectations are written by hand
from the F4 definition (normalized first word).

Upstream prompts.py is loaded from its file (it needs only `regex`); the tests that call upstream
Metrics need pysdd and run in the container.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diagnostics import rescore as RS  # noqa: E402
from src.fixes import f4_exact_scorer as F4  # noqa: E402

pytest.importorskip("regex")
_spec = importlib.util.spec_from_file_location("upstream_prompts", ROOT / "third_party/loco-llm/models/loco/prompts.py")
UP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(UP)
FORMATS = UP.FORMATS

FACT = "An albatross is a bird."
CONTINUATIONS = ["incorrect", "Incorrect.", "not correct", "", "banana", "eyes", "untrue", "not true",
                 "nope", "alright", "copyright", "wrong", "right", "true", "True.", "false", "yes", "no",
                 "positive", "1"]  # scripts/verify/v8_scorer.py
# F4 class per continuation: {continuation: (class, formats where it holds)}; invalid everywhere else.
# Formats: 0 and 4 true/false, 1 and 5 yes/no, 2 and 6 correct/incorrect, 3 and 7 right/wrong.
EXPECTED = {
    "true": ("affirmative", (0, 4)), "True.": ("affirmative", (0, 4)), "yes": ("affirmative", (1, 5)),
    "right": ("affirmative", (3, 7)),
    "false": ("negative", (0, 4)), "no": ("negative", (1, 5)), "wrong": ("negative", (3, 7)),
    "incorrect": ("negative", (2, 6)), "Incorrect.": ("negative", (2, 6)),
}
ALWAYS_INVALID = ["not correct", "", "banana", "eyes", "untrue", "not true", "nope", "alright", "copyright", "positive", "1"]


def expected_class(continuation, k):
    cls, formats = EXPECTED.get(continuation, ("invalid", ()))
    return cls if k in formats else "invalid"


def v8_rows():
    rows = []
    for k, fmt in enumerate(FORMATS):
        prompt = fmt["prompt"].format(fact=FACT)
        cases = {"exact": prompt}
        if prompt.endswith(" "):
            cases["trailing_space_dropped"] = prompt[:-1]
        for case, prefix in cases.items():
            for c in CONTINUATIONS:
                rows.append((k, case, c, prompt, prefix + c))
    return rows


V8 = v8_rows()


def test_v8_set_is_the_240_rows_of_verification_v8():
    assert len(V8) == 240 and len([r for r in V8 if r[1] == "trailing_space_dropped"]) == 80
    assert set(EXPECTED) | set(ALWAYS_INVALID) == set(CONTINUATIONS)


@pytest.mark.parametrize("k,case,c,prompt,decoded", V8, ids=[f"f{r[0]}-{r[1]}-{r[2]!r}" for r in V8])
def test_f4_on_the_v8_synthetic_answers(k, case, c, prompt, decoded):
    aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
    want = expected_class(c, k)
    # what upstream logs: the decoded text after its own str.replace (prompts.py L75)
    logged, labels = UP.postprocess_answers([prompt], [decoded], k)
    assert F4.parser(prompt, logged[0], aff, neg) == want
    assert F4.parser(prompt, decoded, aff, neg) == want  # the decoded text itself gives the same class
    assert F4.continuation(prompt, logged[0]) == c  # the prompt is removed in both prefix cases
    # the secondary scorer is the released one: same label as upstream on every row
    assert int(RS.substring_parser(prompt, logged[0], aff, neg) == "affirmative") == labels[0]


def test_v8_substring_only_and_prompt_leftover_cases_are_invalid_under_f4():
    # the cases V8 flagged: scored 1 by upstream through a substring or through the instruction text
    flagged = 0
    for k, case, c, prompt, decoded in V8:
        aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
        logged, labels = UP.postprocess_answers([prompt], [decoded], k)
        f4 = F4.parser(prompt, logged[0], aff, neg)
        if labels[0] == 1 and f4 != "affirmative":
            flagged += 1
            assert c.strip(".").lower() != aff
    # exact prefix: 24 scored 1 by upstream, 8 of them the label itself (true, True. x2 formats; yes, right x2):
    # 16 are not affirmative under F4. trailing space dropped: 80 scored 1, of which true, True. (f0), yes (f1),
    # right (f3) are affirmative: 76 are not.
    assert flagged == 16 + 76


@pytest.mark.parametrize("text,labels,want", [
    ("truetruetruetrue", ("true", "false"), "invalid"),      # F-IMP epoch 4, Phase 3 (3.3-implication)
    (" true true true true", ("true", "false"), "affirmative"),
    (" yes true true true", ("yes", "no"), "affirmative"),   # SUPER, Phase 3 (3.3-all)
    (" yes true true true", ("true", "false"), "invalid"),
    ("1. true ", ("true", "false"), "invalid"),               # base model, left padded (V6)
    ("1. Yes.", ("yes", "no"), "invalid"),
    (" No.", ("yes", "no"), "negative"),
    ('"true"', ("true", "false"), "affirmative"),
    ("True,", ("true", "false"), "affirmative"),
    ("true/false", ("true", "false"), "invalid"),
    ("\n\ntrue", ("true", "false"), "affirmative"),
    ("correct", ("correct", "incorrect"), "affirmative"),
    ("incorrect", ("correct", "incorrect"), "negative"),
    ("sierp 2", ("true", "false"), "invalid"),
    ("   ", ("true", "false"), "invalid"),
    ("...", ("true", "false"), "invalid"),
])
def test_f4_on_observed_and_edge_strings(text, labels, want):
    assert F4.parse_label(text, *labels) == want


def test_first_word_normalization():
    assert F4.first_word("  True. and more") == "true"
    assert F4.first_word("“YES”") == "yes"
    assert F4.first_word("") == "" and F4.first_word(" \n ") == "" and F4.first_word("!!!") == ""
    assert F4.first_word("un-true") == "un-true"  # only surrounding punctuation is stripped


def test_continuation_strips_the_prompt_in_both_prefix_cases():
    prompt = FORMATS[0]["prompt"].format(fact=FACT)
    assert prompt.endswith("Answer: ")
    assert F4.continuation(prompt, prompt + "true") == "true"
    assert F4.continuation(prompt, prompt[:-1] + "true") == "true"
    assert F4.continuation(prompt, " true") == " true"  # already removed by upstream
    assert F4.continuation(FORMATS[4]["prompt"].format(fact=FACT), FORMATS[4]["prompt"].format(fact=FACT) + " true.") == " true."


# ---- label_prefix, the secondary text parser (D27) -------------------------------------------------

# label_prefix class per continuation: (class, formats). Differences from F4 (EXPECTED): under [yes, no]
# (formats 1 and 5) every continuation starting with "no" is negative: "nope", "not true", "not correct".
PREFIX_EXPECTED = dict(EXPECTED)
PREFIX_ARTIFACTS = {"nope": ("negative", (1, 5)), "not true": ("negative", (1, 5)), "not correct": ("negative", (1, 5))}
PREFIX_EXPECTED.update(PREFIX_ARTIFACTS)


@pytest.mark.parametrize("k,case,c,prompt,decoded", V8, ids=[f"f{r[0]}-{r[1]}-{r[2]!r}" for r in V8])
def test_label_prefix_on_the_v8_synthetic_answers(k, case, c, prompt, decoded):
    aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
    cls, formats = PREFIX_EXPECTED.get(c, ("invalid", ()))
    logged, _ = UP.postprocess_answers([prompt], [decoded], k)
    assert RS.label_prefix_parser(prompt, logged[0], aff, neg) == (cls if k in formats else "invalid")


def test_label_prefix_differs_from_f4_on_the_v8_set_only_in_the_pinned_artifacts():
    differing = set()
    for k, case, c, prompt, decoded in V8:
        aff, neg = FORMATS[k]["label"], FORMATS[k]["negative"]
        logged, _ = UP.postprocess_answers([prompt], [decoded], k)
        if RS.label_prefix_parser(prompt, logged[0], aff, neg) != F4.parser(prompt, logged[0], aff, neg):
            differing.add((c, k))
    assert differing == {(c, k) for c, (_, formats) in PREFIX_ARTIFACTS.items() for k in formats}


@pytest.mark.parametrize("text,labels,want", [
    ("truetruetruetrue", ("true", "false"), "affirmative"),  # F-IMP epoch 4, Phase 3: invalid under F4
    (" yes true true true", ("yes", "no"), "affirmative"),
    (" yes true true true", ("true", "false"), "invalid"),
    ("  yes true yes yes", ("yes", "no"), "affirmative"),     # two leading spaces (EntailmentBank form)
    ("1. true ", ("true", "false"), "invalid"),
    ("True.", ("true", "false"), "affirmative"),              # casefolded on both sides, as F4
    ("untrue", ("true", "false"), "invalid"),
    ("nope", ("yes", "no"), "negative"),
    ("not true", ("yes", "no"), "negative"),
    ("not true", ("true", "false"), "invalid"),
    ("incorrect", ("correct", "incorrect"), "negative"),
    ("", ("true", "false"), "invalid"),
])
def test_label_prefix_on_observed_strings(text, labels, want):
    assert RS.label_prefix_parser("", text, *labels) == want


# ---- re-scoring machinery (src/diagnostics/rescore.py) ----------------------------------------------

SAMPLES = [
    {"subject": "albatross", "predicate": "IsA,bird", "fact": "An albatross is a bird.", "negated_fact": "An albatross is not a bird.", "belief": 1},
    {"subject": "albatross", "predicate": "IsA,fish", "fact": "An albatross is a fish.", "negated_fact": "An albatross is not a fish.", "belief": 0},
    {"subject": "trout", "predicate": "IsA,fish", "fact": "A trout is a fish.", "negated_fact": "A trout is not a fish.", "belief": 1},
    {"subject": "trout", "predicate": "IsA,bird", "fact": "A trout is a bird.", "negated_fact": "A trout is not a bird.", "belief": 0},
]
ANSWERS = [("true", "false"), ("untrue", "truetrue"), (" True.", "banana"), ("false", " true")]


def log_rows(k=0, samples=SAMPLES, answers=ANSWERS):
    """Rows as upstream writes and src/diagnostics/eval_outputs parses them."""
    rows = []
    for s, (a, na) in zip(samples, answers):
        p, np_ = FORMATS[k]["prompt"].format(fact=s["fact"]), FORMATS[k]["prompt"].format(fact=s["negated_fact"])
        (ra, rna), (la, lna) = UP.postprocess_answers([p, np_], [p + a, np_ + na], k)
        rows.append({"prompt": p, "answer": ra, "label": la, "neg_prompt": np_, "neg_answer": rna, "neg_label": lna})
    return rows


def test_beliefs_from_rows_with_the_substring_parser_equal_upstream_labels():
    rows = log_rows()
    b, counts = RS.beliefs_from_rows(rows, SAMPLES, FORMATS[0], RS.substring_parser)
    assert b["beliefs"] == [r["label"] for r in rows] == [1, 1, 1, 0]
    assert b["negated_beliefs"] == [r["neg_label"] for r in rows] == [0, 1, 0, 1]
    assert b["ground_beliefs"] == [1, 0, 1, 0]
    assert b["dict_beliefs"] == {"albatross": {"IsA,bird": 1, "IsA,fish": 1}, "trout": {"IsA,fish": 1, "IsA,bird": 0}}
    assert b["ref_beliefs"] == {"albatross": {"IsA,bird": 1, "IsA,fish": 0}, "trout": {"IsA,fish": 1, "IsA,bird": 0}}
    assert counts["fact"] == {"affirmative": 3, "negative": 1, "invalid": 0}
    assert counts["all"] == {"affirmative": 5, "negative": 2, "invalid": 1}


def test_beliefs_from_rows_with_f4():
    b, counts = RS.beliefs_from_rows(log_rows(), SAMPLES, FORMATS[0], F4.parser)
    assert b["beliefs"] == [1, 0, 1, 0]          # "untrue" is invalid, so not affirmative (D27)
    assert b["negated_beliefs"] == [0, 0, 0, 1]  # "truetrue" and "banana" invalid
    assert counts["fact"] == {"affirmative": 2, "negative": 1, "invalid": 1}
    assert counts["negated"] == {"affirmative": 1, "negative": 1, "invalid": 2}
    assert counts["all"] == {"affirmative": 3, "negative": 2, "invalid": 3}


def test_rows_of_another_dataset_or_format_are_rejected():
    rows = log_rows()
    with pytest.raises(ValueError):
        RS.beliefs_from_rows(rows, list(reversed(SAMPLES)), FORMATS[0], F4.parser)
    with pytest.raises(ValueError):
        RS.beliefs_from_rows(rows, SAMPLES, FORMATS[1], F4.parser)
    with pytest.raises(ValueError):
        RS.beliefs_from_rows(rows[:3], SAMPLES, FORMATS[0], F4.parser)


def test_samples_of_a_loader_and_of_a_batch_list():
    from types import SimpleNamespace

    loader = SimpleNamespace(dataset=SimpleNamespace(samples=SAMPLES))
    assert RS.samples_of(loader) == SAMPLES
    batches = [{k: [s[k] for s in SAMPLES[i:i + 3]] for k in RS.SAMPLE_KEYS} for i in (0, 3)]
    assert RS.samples_of(batches) == SAMPLES


def test_segment_loaders_follow_the_log_order():
    data = {"facts": {"test": {"silver": "c", "silver_antecedents": "a", "silver_consequents": "k"}, "val": {"calibration": "v"}}}
    assert RS.segment_loaders(data, "test", "silver") == [("complete", "c"), ("antecedents", "a"), ("consequents", "k")]
    assert RS.segment_loaders(data, "val", "calibration") == [("complete", "v")]


def _scores(prefix, f1):
    keys = RS.FACT_KEYS + RS.LOGIC_KEYS
    return {prefix + key: (f1 if key == "f1" else 0.5) for key in keys}


def test_identity_block_and_eval_entry():
    up = _scores("test/prompt0_silver_", 0.25)
    up["test/prompt0_silver_antecedents_f1"] = 0.1
    same = dict(up)
    assert RS.identity(up, same) == {"equal": True, "n_keys": 10, "max_abs_diff": 0.0, "differing_keys": [], "missing_in_upstream": []}
    off = dict(up, **{"test/prompt0_silver_f1": 0.26})
    ident = RS.identity(up, off)
    assert ident["equal"] is False and ident["differing_keys"] == ["test/prompt0_silver_f1"]
    assert RS.identity({k: v for k, v in up.items() if not k.endswith("antecedents_f1")}, up)["equal"] is False
    up_with_ppl = dict(up, **{"val/perplexity": 63.4})
    assert RS.identity(up_with_ppl, same)["equal"] is True  # keys the re-scoring does not compute are ignored
    blk = RS.block(up, "test", "silver", 0)
    assert blk["factuality_f1"] == 0.25 and blk["antecedents_f1"] == 0.1 and len(blk["consistency"]) == 8
    assert blk["avg6_recomputed"] == pytest.approx((0.25 + 5 * 0.5) / 6)
    counts = {"affirmative": 1, "negative": 2, "invalid": 3}
    rescored = {"substring": {"scores": same, "answer_counts": counts, "answer_counts_by_segment": {}},
                "first_word": {"scores": off, "answer_counts": counts, "answer_counts_by_segment": {}}}
    entry = RS.eval_entry(up, rescored, "test", "silver", 0)
    assert entry["scorer"] == "first_word" and entry["factuality_f1"] == 0.26 and entry["answer_counts"] == counts
    assert entry["substring_scored"]["factuality_f1"] == 0.25 and entry["substring_identity"]["equal"] is True
    assert list(RS.default_parsers()) == ["substring", "first_word", "label_prefix"]
    rescored["label_prefix"] = {"scores": same, "answer_counts": counts, "answer_counts_by_segment": {}}
    assert RS.eval_entry(up, rescored, "test", "silver", 0)["label_prefix_scored"]["factuality_f1"] == 0.25


def test_rescore_call_reproduces_upstream_metrics_on_a_small_dataset(tmp_path, monkeypatch):
    """Container only (upstream Metrics import pysdd): a log written the way upstream writes it,
    re-scored with the substring parser, gives the scores obtained from upstream's own labels."""
    pytest.importorskip("pysdd")
    torch = pytest.importorskip("torch")
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    from types import SimpleNamespace

    upstream = str(ROOT / "third_party" / "loco-llm")
    monkeypatch.syspath_prepend(upstream)
    try:
        from utils.eval import Metrics
        import models.loco.prompts  # noqa: F401  (rescore_call imports FORMATS from it)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream package not importable here: {type(e).__name__}")

    rows = log_rows()
    log = tmp_path / "outputs_val_e0_calibration_f0.log"
    with open(log, "w", encoding="utf-8") as f:
        for r in rows:  # trainer.py L319
            f.write(f"{(r['prompt'], r['answer'], r['label'], r['neg_prompt'], r['neg_answer'], r['neg_label'])}\n")
    # one collated batch of links, as the DataLoader over upstream Constraints yields it
    constraints = [{"antecedent": ["IsA,bird", "IsA,fish"], "consequent": ["IsA,fish", "IsA,bird"],
                    "s_antecedent": torch.tensor([True, True]), "s_consequent": torch.tensor([False, False])}]
    loader = SimpleNamespace(dataset=SimpleNamespace(samples=SAMPLES))
    data = {"facts": {"val": {"calibration": loader}}, "constraints": {"val": constraints}}
    res = RS.rescore_call(log, data, "val", "calibration", 0, RS.default_parsers())

    labels, neg_labels = [r["label"] for r in rows], [r["neg_label"] for r in rows]
    d, ref = {}, {}
    for s, y in zip(SAMPLES, labels):
        d.setdefault(s["subject"], {})[s["predicate"]] = y
        ref.setdefault(s["subject"], {})[s["predicate"]] = s["belief"]
    want = {
        "f1": sklearn_metrics.f1_score([s["belief"] for s in SAMPLES], labels),
        "negation_consistency": Metrics.negation_consistency(labels, neg_labels),
        "self_consistency": Metrics.consistency(model_beliefs=d, ref_beliefs=d, constraints=constraints),
        "self_inverse_consistency": Metrics.inverse_consistency(model_beliefs=d, ref_beliefs=d, constraints=constraints),
        "self_multihop_consistency": Metrics.multihop_consistency(model_beliefs=d, ref_beliefs=d, constraints=constraints),
        "satisfiability": Metrics.satisfiability(model_beliefs=d, constraints=constraints),
        "consistency": Metrics.consistency(model_beliefs=d, ref_beliefs=ref, constraints=constraints),
        "inverse_consistency": Metrics.inverse_consistency(model_beliefs=d, ref_beliefs=ref, constraints=constraints),
        "multihop_consistency": Metrics.multihop_consistency(model_beliefs=d, ref_beliefs=ref, constraints=constraints),
    }
    got = res["substring"]["scores"]
    assert got == {f"val/prompt0_calibration_{k}": float(v) for k, v in want.items()}
    assert res["substring"]["answer_counts"] == {"affirmative": 5, "negative": 2, "invalid": 1}
    assert res["first_word"]["answer_counts"] == {"affirmative": 3, "negative": 2, "invalid": 3}
    assert res["first_word"]["scores"]["val/prompt0_calibration_f1"] == 1.0  # beliefs 1, 0, 1, 0 equal the ground truth


def _links_loader(torch):
    """A real DataLoader over four links, shuffle False, as upstream builds the constraint loaders."""
    links = [{"antecedent": "IsA,bird", "consequent": "IsA,fish", "s_antecedent": True, "s_consequent": False},
             {"antecedent": "IsA,fish", "consequent": "IsA,bird", "s_antecedent": True, "s_consequent": False}] * 2
    return torch.utils.data.DataLoader(links, batch_size=2, shuffle=False)


def _other_states():
    """Python random and NumPy global generator states, comparable with ==."""
    import random

    np = pytest.importorskip("numpy")
    st = np.random.get_state()
    return random.getstate(), (st[0], st[1].tolist(), st[2], st[3], st[4])


def test_a_dataloader_iterator_advances_the_torch_generator_and_the_guard_restores_it():
    """The defect behind the first all-fixes run's batch order, and its guard, without upstream."""
    torch = pytest.importorskip("torch")
    loader = _links_loader(torch)
    torch.manual_seed(1337)
    before = torch.get_rng_state().clone()
    for _ in loader:
        pass
    assert not torch.equal(torch.get_rng_state(), before)  # shuffle False still draws the iterator's seed
    torch.manual_seed(1337)
    other_before = _other_states()
    with RS.preserved_torch_rng():
        for _ in loader:
            pass
        assert not torch.equal(torch.get_rng_state(), before)
    assert torch.equal(torch.get_rng_state(), before)
    assert _other_states() == other_before
    with pytest.raises(RuntimeError):
        with RS.preserved_torch_rng():
            iter(loader)
            raise RuntimeError("body fails")
    assert torch.equal(torch.get_rng_state(), before)  # restored when the body raises too


def test_rescore_call_leaves_the_torch_generator_unchanged(tmp_path, monkeypatch):
    """Container only: rescore_call on a real constraints DataLoader, every default parser, must not
    advance the global torch CPU generator (the training permutation is drawn from it)."""
    pytest.importorskip("pysdd")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ROOT / "third_party" / "loco-llm"))
    try:
        from utils.eval import Metrics
        import models.loco.prompts  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"upstream package not importable here: {type(e).__name__}")
    rows = log_rows()
    log = tmp_path / "outputs_val_e0_calibration_f0.log"
    with open(log, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{(r['prompt'], r['answer'], r['label'], r['neg_prompt'], r['neg_answer'], r['neg_label'])}\n")
    constraints = _links_loader(torch)
    data = {"facts": {"val": {"calibration": SimpleNamespace(dataset=SimpleNamespace(samples=SAMPLES))}}, "constraints": {"val": constraints}}
    # control: the unguarded body advances the generator (upstream Metrics iterate the loader)
    torch.manual_seed(1337)
    before = torch.get_rng_state().clone()
    other_before = _other_states()
    unguarded = RS._rescore_call(log, data, "val", "calibration", 0, RS.default_parsers(), None)
    assert not torch.equal(torch.get_rng_state(), before)
    assert _other_states() == other_before  # only the torch CPU generator is drawn from
    torch.manual_seed(1337)
    other_before = _other_states()
    guarded = RS.rescore_call(log, data, "val", "calibration", 0, RS.default_parsers())
    assert torch.equal(torch.get_rng_state(), before)  # torch CPU generator
    assert _other_states() == other_before  # Python random and NumPy global generator
    if torch.cuda.is_available():  # the CUDA generator, where there is one (the smoke run checks it on the Spark)
        cuda_before = torch.cuda.get_rng_state().clone()
        RS.rescore_call(log, data, "val", "calibration", 0, RS.default_parsers())
        assert torch.equal(torch.cuda.get_rng_state(), cuda_before)
    assert guarded == unguarded  # the guard changes no score
    d = {}
    for smp, r in zip(SAMPLES, rows):
        d.setdefault(smp["subject"], {})[smp["predicate"]] = r["label"]
    assert guarded["substring"]["scores"]["val/prompt0_calibration_satisfiability"] == float(Metrics.satisfiability(model_beliefs=d, constraints=constraints))
