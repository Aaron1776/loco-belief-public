"""F4: exact label parsing with an explicit invalid category (C4; verification V8).

Upstream postprocess_answers (models/loco/prompts.py L73 to 77) removes the prompt with
str.replace and scores an answer 1 when the affirmative label occurs anywhere in what is left.
"incorrect" contains "correct", "untrue" contains "true", and when the decoded text lacks the
prompt's final space the prompt is not removed at all, so the instruction text itself supplies the
label (V8: 80 of 80 such rows scored 1).

F4 as the plan defines it: the normalized first word of the continuation.
  1. continuation: the text after the prompt. The prompt is removed when the text starts with it,
     and also when it starts with the prompt without its trailing whitespace (the V8
     "trailing_space_dropped" case); the released scorer's leftover is handled the same way, since
     upstream logs the answer after its own str.replace.
  2. first word: the first whitespace-delimited token, with surrounding punctuation and quotation
     marks stripped, casefolded.
  3. class: "affirmative" if the word equals the format's affirmative label, "negative" if it equals
     the negative label, otherwise "invalid".
Convention for upstream's binary metrics (D27): belief 1 for "affirmative" and 0 for "negative" and
"invalid", so an invalid answer counts as not affirmative, as any answer without the label does
under the released scorer; the three counts are reported next to every metric row.

F4 changes no generation. The drivers re-score the outputs log of each upstream Trainer.score()
call (src/diagnostics/rescore.py), keep the released substring-scored numbers as the secondary
metric, and check that re-scoring with the substring rule reproduces upstream's scores exactly.
"""
import string

AFFIRMATIVE, NEGATIVE, INVALID = "affirmative", "negative", "invalid"
CLASSES = (AFFIRMATIVE, NEGATIVE, INVALID)
STRIP_CHARS = string.punctuation + "“”‘’«»"


def continuation(prompt, answer):
    """The generated text after the prompt. `answer` is either the decoded generation or what
    upstream logged after str.replace(prompt, "")."""
    if prompt and answer.startswith(prompt):
        return answer[len(prompt):]
    stem = prompt.rstrip()
    if stem and answer.startswith(stem):
        return answer[len(stem):]
    return answer


def first_word(text):
    """Normalized first word, or "" when the text has none."""
    tokens = text.split()
    return tokens[0].strip(STRIP_CHARS).casefold() if tokens else ""


def parse_label(text, affirmative, negative):
    """Class of a continuation under F4."""
    word = first_word(text)
    if word and word == affirmative.casefold():
        return AFFIRMATIVE
    if word and word == negative.casefold():
        return NEGATIVE
    return INVALID


def parser(prompt, answer, affirmative, negative):
    """Parser interface of src/diagnostics/rescore.py: (prompt, logged answer, labels) -> class."""
    return parse_label(continuation(prompt, answer), affirmative, negative)
