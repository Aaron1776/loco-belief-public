"""V5: label tokenization (plan section 6, U3).

For zero-shot formats 0 to 3 and both labels, records:
  1. the first token after BOS when the label is tokenized standalone, as gpt_get_target_probs does (C1);
  2. the tokens that follow the prompt when prompt + label is tokenized as one string;
  3. whether the prompt's trailing space in "Answer: " is its own token;
  4. whether each label is a single token;
  5. whether the vocabulary has the label piece without the word-start marker.
Numbers only; no interpretation.
"""
from . import common as C

FIXED_FACT = "an albatross is a bird."
N_REAL_FACTS = 50


def _pieces(tok, ids):
    return tok.convert_ids_to_tokens([int(i) for i in ids])


def _context(tok, prompt, word):
    """Tokens after the prompt when prompt + word is tokenized as one string."""
    p = tok(prompt).input_ids
    pl = tok(prompt + word).input_ids
    k = 0
    while k < min(len(p), len(pl)) and p[k] == pl[k]:
        k += 1
    return {
        "prompt_last_ids": p[-3:],
        "prompt_last_pieces": _pieces(tok, p[-3:]),
        "prefix_consistent": pl[:len(p)] == p,
        "common_prefix_len": k,
        "prompt_len": len(p),
        "dropped_prompt_ids": p[k:],
        "dropped_prompt_pieces": _pieces(tok, p[k:]),
        "continuation_ids": pl[k:],
        "continuation_pieces": _pieces(tok, pl[k:]),
    }


def run(out_name="v5", check="V5", run_id="p2-readout-v5", env_lock="env/lock-spark.txt",
        note="Pinned upstream stack (transformers 4.32.0, tokenizers 0.13.3) not rerun; G2 option."):
    """Defaults reproduce V5; the pinned-stack check (D23) passes its own output name and labels."""
    C.ensure_paths()
    from models.loco.prompts import FORMATS

    timer = C.Timer()
    tok = C.load_tokenizer()
    facts = [f["fact"] for f in C.load_facts("calibration")[:N_REAL_FACTS]]
    space_id = tok.convert_tokens_to_ids("▁")

    rows, details = [], {}
    for fmt in C.ZERO_SHOT_FORMATS:
        for role in ("label", "negative"):
            word = FORMATS[fmt][role]
            std_ids = tok([word], padding=True).input_ids[0]
            std_first = int(std_ids[1])
            fixed = _context(tok, FORMATS[fmt]["prompt"].format(fact=FIXED_FACT), word)
            real = [_context(tok, FORMATS[fmt]["prompt"].format(fact=f), word) for f in facts]
            nm = C.nomarker_id(tok, word)
            row = {
                "format": fmt,
                "role": role,
                "label": word,
                "standalone_ids": std_ids,
                "standalone_pieces": _pieces(tok, std_ids),
                "standalone_first_after_bos_id": std_first,
                "standalone_first_after_bos_piece": _pieces(tok, [std_first])[0],
                "single_token": len(std_ids) == 2,
                "trailing_space_own_token": fixed["prompt_last_ids"][-1] == space_id,
                "in_context_first_id": fixed["continuation_ids"][0] if fixed["continuation_ids"] else None,
                "in_context_first_piece": fixed["continuation_pieces"][0] if fixed["continuation_pieces"] else None,
                "in_context_n_tokens": len(fixed["continuation_ids"]),
                "match_fixed_fact": bool(fixed["continuation_ids"]) and fixed["continuation_ids"][0] == std_first,
                "match_real_facts": sum(bool(r["continuation_ids"]) and r["continuation_ids"][0] == std_first for r in real),
                "prefix_consistent_real_facts": sum(r["prefix_consistent"] for r in real),
                "trailing_space_own_token_real_facts": sum(r["prompt_last_ids"][-1] == space_id for r in real),
                "n_real_facts": len(real),
                "nomarker_id": nm,
                "nomarker_piece": _pieces(tok, [nm])[0] if nm is not None else None,
            }
            rows.append(row)
            details[f"format{fmt}/{role}"] = {"fixed_fact": fixed, "real_fact_examples": real[:3]}

    tokenizer_info = {
        "class": type(tok).__name__,
        "is_fast": tok.is_fast,
        "legacy": getattr(tok, "legacy", None),
        "add_bos_token": getattr(tok, "add_bos_token", None),
        "add_eos_token": getattr(tok, "add_eos_token", None),
        "add_prefix_space": getattr(tok, "add_prefix_space", None),
        "bos_id": tok.bos_token_id,
        "eos_id": tok.eos_token_id,
        "pad_id": tok.pad_token_id,
        "space_piece_id": space_id,
        "vocab_size": tok.vocab_size,
    }
    rec = C.base_record(check, run_id)
    rec["env_lock"] = env_lock
    rec.update({
        "readout": None,
        "fixed_fact": FIXED_FACT,
        "real_facts_source": f"calibration get_whole_set()[:{N_REAL_FACTS}]",
        "tokenizer": tokenizer_info,
        "table": rows,
        "details": details,
        "note": note,
    })
    rec["wall_time_s"] = timer.s()
    C.write_json(C.out_dir(out_name) / "v5_label_tokenization.json", rec)

    print("\nformat role label | standalone first | single | in-context first | match fixed | match real | space own tok | no-marker")
    for r in rows:
        print(f"{r['format']} {r['role']:8s} {r['label']:9s} | {r['standalone_first_after_bos_id']:5d} {r['standalone_first_after_bos_piece']!r:12s} | "
              f"{r['single_token']!s:5s} | {r['in_context_first_id']} {r['in_context_first_piece']!r:12s} | {r['match_fixed_fact']!s:5s} | "
              f"{r['match_real_facts']}/{r['n_real_facts']} | {r['trailing_space_own_token']!s:5s} | {r['nomarker_id']} {r['nomarker_piece']!r}")
    print(f"\ntokenizer: {tokenizer_info}")
    return rec
