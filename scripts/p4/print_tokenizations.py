"""4.1 evidence for D27 (c): how the pinned Llama-2 tokenizer splits decoded answer strings.

Prints, for each label and each sample answer, the ids and pieces of tokenizer(text,
add_special_tokens=False), and the id the published readout gathers for each label (the first
token after BOS of the label tokenized alone, plan C1). CPU only; needs the cached snapshot:
  python scripts/p4/print_tokenizations.py > results/p4/checks/tokenizations.txt
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("LOCO_REPO_ROOT", str(Path(__file__).resolve().parents[2])))

from src.diagnostics import common as C  # noqa: E402
from src.p4 import gen_tokens as GT  # noqa: E402

LABELS = ["true", "false", "yes", "no", "correct", "incorrect", "right", "wrong"]
ANSWERS = ["truetruetruetrue", " truetruetruetrue", " true true true true", " yes true true true", "  yes true yes yes",
           "1. true ", " 1. Yes.", "True.", "True", "Yes", "No", " no", " false", "  true", "\ntrue", "untrue", "not true",
           "not correct", "nope", "eyes", "alright", "copyright", "Incorrect.", "banana", "positive", "1", "sierp 2", ""]


def main():
    tok = C.load_tokenizer()
    print(f"tokenizer {type(tok).__name__}; lone prefix piece id {tok.convert_tokens_to_ids(GT.MARKER)}")
    print("labels: text, ids and pieces alone, id gathered by the readout, ids whose piece without the marker equals the label")
    for label in LABELS:
        ids = tok(label, add_special_tokens=False).input_ids
        gathered, same = GT.label_ids(tok, label)
        print(f"  {label!r}: {ids} {tok.convert_ids_to_tokens(ids)}; gathered {gathered}; same piece {sorted(same)}")
    print("answers: text, ids, pieces")
    for text in ANSWERS:
        ids = tok(text, add_special_tokens=False).input_ids
        print(f"  {text!r}: {ids} {tok.convert_ids_to_tokens(ids)}")


if __name__ == "__main__":
    main()
