"""Phase 4 bookkeeping for the training driver. Observation only: nothing here changes a value
the trainer computes or consumes a random number.

E1 pattern (verification V3, V4): an `implication` sample whose antecedent is ungrounded (-1) and
whose consequent is grounded to the value that makes its literal true (ground label equal to the
literal sign). For exactly these samples pysdd returns the partial model {2: v} and upstream sl()
reads the antecedent's probability in the consequent's place. The count per training batch goes
into train_log.jsonl, so the first batch where a run with F1 can differ from a run without it is
known from the log (D26 addition 2, verification 4.2).
"""


def is_e1_pattern(signs, grounding):
    """signs (s_antecedent, s_consequent), grounding (g_antecedent, g_consequent) or None."""
    if grounding is None:
        return False
    ga, gc = int(grounding[0]), int(grounding[1])
    return ga == -1 and gc in (0, 1) and gc == int(signs[1])


def e1_pattern_count(batch_symbols, batch_facts, constraint):
    """Number of E1-pattern samples in one sl() call, counted on the arguments the trainer passes
    (trainer.py L252 to 258). The pattern is counted for `implication` and `all`; upstream's loss is
    wrong on it only for `implication` (V3). 0 for `negation` (no grounding is passed)."""
    if batch_facts is None or constraint == "negation":
        return 0
    return sum(is_e1_pattern((int(s[0]), int(s[1])), g) for s, g in zip(batch_symbols, batch_facts))


def observe_sl(cm, on_count):
    """Wrap cm.sl on the instance: report the E1-pattern count of each call, then call the original
    with the same arguments."""
    orig = cm.sl

    def sl(*args, **kwargs):
        symbols = kwargs.get("batch_symbols", args[2] if len(args) > 2 else None)
        facts = kwargs.get("batch_facts", args[3] if len(args) > 3 else None)
        ctype = kwargs.get("constraint", args[4] if len(args) > 4 else None)
        on_count(e1_pattern_count(symbols, facts, ctype))
        return orig(*args, **kwargs)

    cm.sl = sl
    return orig
