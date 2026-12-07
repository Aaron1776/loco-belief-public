"""F7: generation pad id taken from the tokenizer (verification V10; shim S-gen-pad).

The NousResearch snapshot's generation_config.json has pad_token_id 32000, an id outside the
32,000-row embedding. Upstream infer_fact (models/loco/model.py L311) passes no pad id, so on our
stack generate fills rows that have finished with 32000 and the next decoding step fails with a
device-side assert (V10). The fix sets the HF model's generation_config.pad_token_id to the
tokenizer's pad id after QA() is built.

This is the same operation as the Phase 3 shim S-gen-pad (--gen-pad-from-tokenizer,
src/diagnostics/released_eval.apply_gen_pad). Phase 3 and the F1-only run of Phase 4 record it as a
shim; runs of the corrected condition record it as fix F7 (D27).
"""


def install(qa):
    from src.diagnostics.released_eval import apply_gen_pad

    old, new = apply_gen_pad(qa)
    return {"generation_config.pad_token_id_old_new": [old, new], "tokenizer_pad_token_id": qa.tokenizer.pad_token_id}
