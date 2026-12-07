"""F3: left padding for generation (C9; verification V6).

Upstream QA.infer_fact (models/loco/model.py L307 to 312) tokenizes the evaluation prompts with the
tokenizer's padding side and calls generate. On the quantized decoder path that side is "right"
(L267), so every padded prompt is continued after its padding tokens; V6 measured non-label text on
every right-padded prompt where left padding returned labels.

The fix wraps infer_fact on the QA instance: the tokenizer's padding side is "left" for the
duration of the call and is put back afterwards, also when the call raises. The wrapped upstream
method does everything else (sampling arguments, max_new_tokens, decoding), and the training
readout keeps the tokenizer's own side (F2 reads the position from the mask).
"""
SIDE = "left"


def install(qa):
    """Replace qa.infer_fact by a wrapper that pads on the left during the call. Idempotent."""
    if getattr(qa.infer_fact, "f3_wrapped", None) is not None:
        return {"patched": "QA.infer_fact (instance attribute)", "padding_side_during_generate": SIDE,
                "padding_side_otherwise": qa.tokenizer.padding_side, "already_installed": True}
    upstream_infer_fact = qa.infer_fact  # bound upstream method

    def infer_fact(quests):
        tok = qa.tokenizer
        side = tok.padding_side
        tok.padding_side = SIDE
        try:
            return upstream_infer_fact(quests)
        finally:
            tok.padding_side = side

    infer_fact.f3_wrapped = upstream_infer_fact
    qa.infer_fact = infer_fact
    return {"patched": "QA.infer_fact (instance attribute)", "padding_side_during_generate": SIDE,
            "padding_side_otherwise": qa.tokenizer.padding_side}
