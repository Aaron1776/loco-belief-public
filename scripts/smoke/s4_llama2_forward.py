"""S4: load LLaMA-2-7B in 4-bit NF4 (upstream settings), run one forward pass, record peak memory.

Same procedure as S1 on the checkpoint named in the authors' EntailmentBank script (plan C19).
Records the Hugging Face commit so the exact weights are pinned (plan 1.3).

Usage: python scripts/smoke/s4_llama2_forward.py [--model MODEL_ID]
"""
import argparse

from s1_4bit_forward import run

DEFAULT_MODEL = "NousResearch/Llama-2-7b-hf"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    run(parser.parse_args().model, "S4")
