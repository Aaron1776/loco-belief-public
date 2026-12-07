# loco-belief-public

Code and results for the course project **What the Semantic Loss Measures: Belief Readout and Evaluation Polarity in Logically Consistent Language Models** (NeSym, Fall 2026).

The project re-examines the LoCo-LM method of Calanzone, Teso and Vergari (ICLR 2025), which fine-tunes a language model with a semantic loss so that its answers obey logical rules. It reproduces the released method, fixes implementation issues, compares three ways of reading a belief from the model (the readout), and evaluates on a multi-hop set built from the Mondo disease ontology whose conclusions are half true and half false.

The final report is in `report/final_report.pdf`.

## Repository layout

| Path | Contents |
|---|---|
| `third_party/loco-llm` | The authors' released code, a git submodule pinned at commit `e3fe102`. It is never modified. |
| `src/fixes/` | The implementation fixes, each a separate module behind its own flag (`--fix-f1` and so on). With every flag off the released code path runs unchanged. |
| `src/wmc.py`, `src/p5/`, `src/p7/` | The model count and the three readouts (published, renormalized, two-label). |
| `src/ontology/`, `src/p6eval/`, `src/p8/` | Construction of the Mondo chain set and its metrics. |
| `src/diagnostics/` | Scorers (released substring scorer, first-word scorer) and probes used by the checks. |
| `scripts/` | Launchers and table generators, one folder per phase of the work. |
| `configs/` | Training and evaluation configurations. |
| `tests/` | Unit tests (pytest). |
| `data/derived/` | Small derived data kept in git: the data split and the Mondo chain set (`data/derived/ontology/`). |
| `results/` | Generated tables, metrics and logs for every run reported. |
| `env/` | Dockerfile, pinned requirements and lock files. |
| `patches/` | Small patches applied to copies of upstream evaluation scripts at run time. |

This is the public release of the project repository, published as a single commit. Two things differ from the working repository:

- The project's internal planning, decision and verification logs are not included. Comments in the code and notes in the result files that cite a decision or a check by number (for example `D27` or `verification 4.3`) refer to those logs.
- Host names, login names and local paths in the run records under `results/` and in the Alpine lock files under `env/` were replaced with placeholders (`dgx-spark`, `user`, `/tmp/scratch`). Nothing else in the records was changed.

## Requirements

- **Tests only:** Python 3 with `pytest`. No GPU and no data are needed; tests that need PyTorch, PySDD or the datasets skip themselves.
- **Training and evaluation:** a GPU machine with Docker and the NVIDIA container runtime. All runs in the report used an NVIDIA DGX Spark (aarch64, 128 GB) with the image built from `env/Dockerfile` (NGC PyTorch 25.11, pinned by digest).
- **Model access:** LLaMA-2-7b from Hugging Face (a gated model). Log in on the host so the token sits in the Hugging Face cache; no token belongs in this repository.

## Setup

Clone with the submodule:

```bash
git clone --recurse-submodules https://github.com/Aaron1776/loco-belief-public.git
```

Build the image from the repository root:

```bash
docker build -t loco-belief:dev -f env/Dockerfile env
```

Start the long-lived container `loco`, with the repository mounted at `/workspace` and the Hugging Face cache at `/hf_cache`:

```bash
docker run -dit --gpus all --name loco --shm-size=16g --ulimit memlock=-1 --ulimit stack=67108864 -v "$PWD":/workspace -v ~/hf_cache:/hf_cache -e HF_HOME=/hf_cache loco-belief:dev
```

Download the datasets used by the released code (BeliefBank, EntailmentBank) into `data/raw/`, which is not kept in git:

```bash
gdown 1uAf4VEbok7CI5W34F7SzsJGU2t3YzN5W -O data/raw/datasets.tar.gz
```

```bash
tar -xzf data/raw/datasets.tar.gz -C data/raw/
```

The Mondo chain set is already in `data/derived/ontology/` (`chains_mondo.jsonl.gz`, `statements_mondo.tsv`), so the ontology itself is only needed to regenerate it. The ontology release and its checksum are pinned in `src/ontology/sources.py`.

## How to test

On any machine, from the repository root:

```bash
python3 -m pytest -q tests --ignore=tests/test_e1_ordering.py
```

This runs the CPU tests (896 passed and 352 skipped on a laptop without PyTorch or the data; `test_e1_ordering.py` needs PySDD and is run in the container).

The full suite, inside the container with the GPU hidden:

```bash
docker exec -u 1000:1000 -w /workspace -e PYTHONPATH=/workspace -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 loco /workspace/scripts/upstream_env.sh python -m pytest -p no:cacheprovider -q -rs /workspace/tests
```

`scripts/upstream_env.sh` runs a command against the upstream code with this repository's data layout. Four short GPU smoke checks (4-bit forward pass, LoRA backward pass, PySDD, LLaMA-2 forward pass) are in `scripts/smoke/`.

## How to run

Every launcher is run on the GPU host from the repository root, starts its jobs inside the `loco` container, and documents its modes in the comment block at the top of the file. `PRINT_ONLY=1` in front of `scripts/p4/run_train.sh`, `scripts/p4/run_eval_set.sh` or `scripts/p6/run_onto_set.sh` prints the commands without running anything. Training runs take several GPU hours each and are meant to be started inside `tmux`.

**Train.** `<variant>` is `implication` (F-IMP) or `all` (SUPER).

| Readout | Command |
|---|---|
| Published, with all fixes | `scripts/p4/run_train.sh <variant> all` |
| Released code, no fix | `scripts/p4/run_train.sh <variant> none` |
| Renormalized | `PHASE=5 READOUT=renormalized LOG_SPACE=1 scripts/p4/run_train.sh <variant> all` |
| Two-label | `scripts/p7/run_p7.sh train_imp` or `scripts/p7/run_p7.sh train_all` |

Set `SEED=1338` in front of a command for the second training seed (the default is 1337).

**Evaluate on BeliefBank and EntailmentBank.** `scripts/p4/run_eval_set.sh <run tag>` for the published and renormalized runs; `scripts/p7/run_p7.sh eval_imp` or `eval_all` for the two-label runs, followed by `post_imp` or `post_all` for the CPU post-processing. Label-probability readings come from `scripts/p5b/run_prob_set.sh`.

**Evaluate on the Mondo set.** `scripts/p6/run_onto_set.sh dryrun` checks every job on the CPU; `first` and `rest` run the evaluations on the GPU. The chain set itself is rebuilt with `scripts/p6/generate_chains.py --ontology mondo` in the ontology container set up by `scripts/p6/setup_container.sh` (ROBOT and the ELK reasoner).

**Regenerate the tables.** The tables are generated from the stored run outputs, on the CPU:

| Generated table | Script | Used for |
|---|---|---|
| `results/p7/summary_p7.md` | `scripts/p7/compare.py` | Readout comparison on BeliefBank, untrained formats, EntailmentBank counts |
| `results/p5b/summary_p5b.md` | `scripts/p5b/summarize.py` | Label-probability readings and label-pair mass |
| `results/p6/eval/summary_p6.md` | `scripts/p6/eval_tables.py` | Mondo statement accuracy and chain consistency |
| `results/p8/consistency_s.md` | `scripts/p8/consistency_s.py` | Chain consistency without the disjointness premise |
| `results/p4/summary_p4_*.md` | `scripts/p4/run_g4_tables.sh` | Reproduction and corrected runs |

## Reference

Calanzone, D., Teso, S., and Vergari, A. (2025). Logically consistent language models via neuro-symbolic integration. ICLR 2025. Released code: https://github.com/ddidacus/loco-llm
