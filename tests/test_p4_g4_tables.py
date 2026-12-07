"""scripts/p4/run_g4_tables.sh compare_all: its source lists cover every re-scored F-IMP and SUPER file present."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "p4" / "run_g4_tables.sh"
PENDING = "results/p4/rescored/implication_ctrl1338/"  # run 4's files exist only after its post-processing


def expanded_script():
    text = SCRIPT.read_text()
    names = dict(re.findall(r"^([A-Z0-9_]+)=(\S+)$", text, flags=re.M))
    for _ in range(3):  # values may refer to other names
        for k, v in names.items():
            text = text.replace("${" + k + "}", v).replace("$" + k + "/", v + "/")
    return text


def test_compare_all_names_every_rescored_implication_and_super_file():
    text = expanded_script()
    block = text[text.index("compare_all() {"):]
    named = set(re.findall(r"results/p4/(?:rescored|p3_rescored)/\S+?\.json", block))
    present = set()
    for d in [ROOT / "results/p4/p3_rescored", *sorted((ROOT / "results/p4/rescored").iterdir())]:
        for p in d.glob("results__*.json"):
            if "negation" not in p.name:
                present.add(p.relative_to(ROOT).as_posix())
    assert present, "no re-scored files found"
    missing = sorted(present - named)
    assert not missing, f"re-scored files not in compare_all: {missing}"
    for path in sorted(named):
        assert (ROOT / path).exists() or path.startswith(PENDING), f"named but absent and not pending: {path}"
    assert any(p.startswith(PENDING) for p in named)


def test_compare_all_lists_the_seven_training_runs_and_both_modes_are_accepted():
    text = expanded_script()
    for run in ("results/p3/3_implication_published_f01_1337", "results/p3/3_all_published_f01_1337", "results/p3/3_negation_published_f01_1337",
                "results/p4/4_implication_published_f01_1337_F1", "results/p4/4_implication_published_f01_1337_F123467_r2",
                "results/p4/4_all_published_f01_1337_F123467", "results/p4/4_implication_published_f01_1338"):
        assert run in text
    assert "--paper implication" in text and "--paper all" in text
    assert '[ "$MODE" != class_ids ] && [ "$MODE" != compare_all ]' in SCRIPT.read_text()
    assert chr(0x2014) not in SCRIPT.read_text()
