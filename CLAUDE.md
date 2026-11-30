# Project: stair-lab/ZIP-FIT

**Doc link:** <https://github.com/stair-lab/ZIP-FIT/blob/main/AGENTS.md>

**TLDR:** Research repository and `zip-fit` PyPI package (`https://pypi.org/project/zip-fit/`, Apache 2.0) for embedding-free data selection via Normalized Compression Distance (NCD). Follow Brando's shared `agents-config` rules, commit straight to `main` using numbered experiment folders (no feature branches), keep frozen paper/submission packages intact unless asked, verify deterministically before pushing, and run model-reviewer QA only when Brando explicitly requests it (`AGENTS.md` and `CLAUDE.md` are byte-identical).

## Start here

At each new non-trivial task, refresh and read `~/agents-config/INDEX_RULES.md`, and follow its triggered rules:

```bash
if [ -d "$HOME/agents-config/.git" ]; then git -C "$HOME/agents-config" pull --ff-only
else git clone https://github.com/brando90/agents-config.git "$HOME/agents-config"; fi
```

Also read `~/agent-sync/PRIORITIES.md`, `~/agent-sync/coding/STATE.md`, and the last 20 lines of `~/agent-sync/coding/log.md` at task start, and append one log line at task end.

## Core House Rules

1. **No branches on research repos (Trigger Rules 39 & 88):** Work straight on `main` (after `git fetch origin` and fast-forward sync per Hard Rule 2). Put new experiments in `experiments/NN_<descriptive_setup>_start_<DDMonYYYY>/` (next free two-digit number: `11_`). Do not create branches, PRs, or GitHub issues as substitutes. Merge and delete any leftover non-`main` branches.
2. **Verification & opt-in QA (Hard Rule 3):** Run deterministic checks (`python3 -m pytest -v`, `python3 example2.py`, `cmp -s CLAUDE.md AGENTS.md`, `git diff --check`, secret scan) on every change before pushing. Model-reviewer QA (`light QA`, `mid QA` / `qa`, `mega QA`) runs **only** when Brando explicitly asks for it.
3. **No secrets in Git (Hard Rule 1):** Load tokens (`HF_TOKEN`, `~/keys/master_hf_token.txt`, etc.) at runtime only; never commit API keys or HuggingFace tokens. Inspect staged diffs before committing.
4. **Preserve frozen paper/submission packages:** Do not alter `paper_latex/DMLR_2026_ZipFit/`, `paper_latex/TMLR_2026_ZipFit/`, `experiments/01_dmlr_submission/`, or `experiments/03_tmlr_submission/` unless explicitly instructed.
5. **Responses (Hard Rules 4, 5, 10 & Trigger Rules 41, 79):** Keep replies short, results-first, spell-checked (`Miranda`), expand acronyms on first use, and close substantive replies with `[p N/10]` next steps, `**Snapshot:**`, and `**TLDR-end:** [ZIP-FIT: <task>] ...`.

## Project Overview

**ZIP-FIT** (Embedding-Free Data Selection via Compression-Based Alignment) selects training sequences from large source corpora that align with a target distribution using compression-based Normalized Compression Distance (NCD):

```text
NCD(A, B) = (compress(A + B) - min(compress(A), compress(B))) / max(compress(A), compress(B))
similarity = 1 - NCD(A, B)
```

- **Paper:** <https://arxiv.org/abs/2410.18194>
- **PyPI package:** `pip install zip-fit` (<https://pypi.org/project/zip-fit/>)
- **License:** Apache 2.0
- **Core compute:** 1 CPU node (`multiprocessing.Pool` across CPU cores)

## Repository Structure

```text
ZIP-FIT/
├── zip_fit/                        # Published package + research submodules
│   ├── __init__.py                 # Public API: ZIPFIT, compute_zipfit_alignment
│   ├── zipfit.py                   # Core ZIPFIT class & compression helpers
│   ├── lean4_utils.py / utils.py   # Lean 4 / training helpers
│   ├── data_src/                   # Math/Putnam dataset prep scripts
│   ├── eval/                       # Evaluation scripts & prompt templates
│   ├── main/                       # Training/eval entry points
│   ├── metrics/                    # TFA, TFCE, Lean 4 pass@k, log-likelihood metrics
│   └── nn_train/                   # Trainer/SFTTrainer/callbacks
├── tests/
│   └── test_zipfit.py              # Deterministic pytest suite for core zip_fit
├── experiments/                    # Numbered experiments + submission packages
│   ├── 00_model_tokenizers/
│   ├── 01_dmlr_submission/         # DMLR fallback submission package (frozen)
│   ├── 02_train_math_select/
│   ├── 03_tmlr_submission/         # Active TMLR submission package (frozen)
│   ├── 04_sanity_check_tfa/
│   ├── 05_sanity_check_tfce_log_likelihood_gold_ref/
│   ├── 06_lm_harness_evals/
│   ├── 07_create_math_select/
│   ├── 08_train_eval_lean4/
│   ├── 09_tmlr_10742_major_revision_start_29Nov2026/ # TMLR #10742 reviews & major revision plan
│   ├── 10_dmlr_submission_v2_start_29Nov2026/ # DMLR v2 submission package + CPU mechanics study
│   ├── AF/                         # Autoformalization (AF) experiments
│   ├── rebuttals/zipfit/           # Rebuttal fine-tuning & eval script
│   └── playground/                 # Exploratory scripts
├── data/                           # MiniF2F, ProofNet, Putnam-AXIOM prep & splits
├── paper_latex/                    # LaTeX sources & PDFs (DMLR_2026_ZipFit, TMLR_2026_ZipFit)
├── example.py                      # HuggingFace dataset selection example
├── example2.py                     # Offline gzip/lz4 alignment demo
├── pyproject.toml                  # PEP 518 build & pytest configuration
├── setup.py                        # Setuptools configuration
├── AGENTS.md / CLAUDE.md           # Byte-identical agent instructions
└── README.md                       # Package & research setup documentation
```

## Public API & Compression Defaults

```python
from zip_fit import ZIPFIT, compute_zipfit_alignment
```

- `ZIPFIT(..., compression_algorithm="lz4", compress_level=None)` and `compute_zipfit_alignment(..., compression_algorithm="gzip", compress_level=None)` default `compress_level=None` per backend: `"gzip" -> 1`, `"lz4" -> 0`, `"zstd" -> 1`, `"brotli" -> None` (library default), `"lzma" -> None` (library default). Passing `compress_level=0` with `"gzip"` emits a `UserWarning` because Python's `gzip` level `0` disables compression (store mode).
- `zstandard` (`"zstd"`) and `brotli` (`"brotli"`) are optional backends imported lazily only when requested (`pip install -e ".[compression]"`). Keep core `import zip_fit` free of heavy or optional imports.
- Multiprocessing workers in `zip_fit/zipfit.py` are module-level functions so macOS `spawn` works even when `load_fn`/`parse_fn` are local closures.

## Development & Deterministic Verification Commands

```bash
pip install -e ".[dev]"
python3 -m pytest -v
python3 example2.py
cmp -s CLAUDE.md AGENTS.md
git diff --check
```

- Keep `version` synchronized between `pyproject.toml` and `setup.py`.
- Keep heavy GPU/Lean/LLM dependencies in `[project.optional-dependencies].research`, never in core `dependencies`.
- Maintain `AGENTS.md` and `CLAUDE.md` byte-identical at all times.
