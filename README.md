# Data Selection for Language Models via Compression

[![PyPI](https://img.shields.io/pypi/v/zip-fit.svg)](https://pypi.org/project/zip-fit/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![arXiv](https://img.shields.io/badge/arXiv-2410.18194-00ff00.svg)](https://arxiv.org/abs/2410.18194)

This repository hosts the [ZIP-FIT](https://arxiv.org/abs/2410.18194) data selection framework, designed to effectively and efficiently select relevant training data for language models from any data source based on a specified target dataset.

ZIP-FIT is optimized for:
- Rapid, large-scale data selection from extensive raw text datasets.
- Identifying data that closely aligns with the distribution of a given target dataset (e.g., domain-specific data, HumanEval, etc.).

Compute needed:
- 1 CPU node

![ZIP-FIT figure](image.png)

## Quickstart

Install from [PyPI (`zip-fit`)](https://pypi.org/project/zip-fit/):
```bash
pip install zip-fit
```

Or install from source in editable mode (with optional compression backends or dev tools):
```bash
pip install -e ".[dev]"
# Optional extra compression backends (zstd, brotli):
pip install -e ".[compression]"
```

To select data, initialize a `ZIPFIT` object and call `run()`:
```python
from zip_fit import ZIPFIT

source_dataset = "/path/to/source.jsonl"
target_dataset = "/path/to/target.jsonl"
top_k = 10000

zipfit = ZIPFIT(source_dataset, target_dataset, k=top_k, output_file="top_k_sequences.jsonl")
zipfit.run()
```
Executing this process will generate a jsonl file named `top_k_sequences.jsonl`, containing 10,000 documents. For optimal performance, it is recommended to use uncompressed jsonl files stored on local file storage for all data paths, and to utilize as many CPU cores as possible. You can provide custom functions for reading the data paths and extracting the text field from each example using the `{source,target}_load_fn` and `{source,target}_parse_fn` parameters in the constructor.

## Examples

### Computing Gzip Alignment (Quick Demo)

You can compute compression-based alignment directly on Python lists of strings without downloading any datasets using `compute_zipfit_alignment` (see [`example2.py`](example2.py)):

```python
from zip_fit import compute_zipfit_alignment

target_code = [
    "def binary_search(arr, target):\n"
    "    lo, hi = 0, len(arr) - 1\n"
    "    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n"
    "        if arr[mid] == target:\n"
    "            return mid\n"
    "        if arr[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n"
]
aligned_code = [
    "def linear_search(arr, target):\n"
    "    for idx, val in enumerate(arr):\n"
    "        if val == target:\n"
    "            return idx\n"
    "    return -1\n"
]
unrelated_prose = [
    "Preheat the oven to 375 degrees Fahrenheit, whisk flour and sugar, and bake."
]

print("aligned (gzip):", compute_zipfit_alignment(aligned_code, target_code, compression_algorithm="gzip"))
print("unrelated (gzip):", compute_zipfit_alignment(unrelated_prose, target_code, compression_algorithm="gzip"))
```

Run the included demo script directly:
```bash
python example2.py
```

### Selecting Data from HuggingFace Datasets

HuggingFace datasets can also be used in either `source_dataset` or `target_dataset` (see [`example.py`](example.py)). However, please note that streaming a large raw dataset directly may result in slow performance; this approach is better suited for target datasets:

```python
from zip_fit import ZIPFIT
from datasets import load_dataset

source_dataset = "/path/to/source.jsonl"
target_dataset = "openai/openai_humaneval"

def target_load_dataset_fn(dataset):
    return load_dataset(dataset, split="test", trust_remote_code=True)

def target_parse_example_fn(ex):
    return f"Problem description: {ex['prompt']} \nCanonical solution: {ex['canonical_solution']}"

zip_fit_instance = ZIPFIT(
    source_dataset=source_dataset,
    target_dataset=target_dataset,
    target_load_fn=target_load_dataset_fn,
    target_parse_fn=target_parse_example_fn,
    k=100000,
    output_file="top_k_sequences.jsonl",
    compression_algorithm="gzip",  # Or 'lz4' (default for ZIPFIT)
)

zip_fit_instance.run()
```
You can specify different compression algorithms (`gzip`, `lz4`, `zstd`, `brotli`, `lzma`). By default, `compress_level=None` selects light compression matching the paper (`1` for `gzip`/`zstd`, `0` for `lz4`, library default for `brotli`/`lzma`).

## Citation Information

Paper: <https://arxiv.org/abs/2410.18194>
```bibtex
@article{obbad2024zipfit,
  author = {Elyas Obbad and Iddah Mlauzi and Brando Miranda and Rylan Schaeffer and Kamal Obbad and Suhana Bedi and Sanmi Koyejo},
  title = {ZIP-FIT: Embedding-Free Data Selection via Compression-Based Alignment},
  year = {2024},
  journal = {arXiv preprint arXiv:2410.18194},
}
```

## Research Dev Install: ZIP-FIT + PyPantograph + Mathlib4 + Lean 4

For autoformalization and Lean 4 metric experiments in `experiments/` and `zip_fit/metrics/`, below are notes for setting up a **conda** environment named `zip_fit` with Lean 4, PyPantograph, Mathlib4, and vLLM.

### 1. Create & Activate the `zip_fit` Conda Environment

```bash
conda create -n zip_fit python=3.11
conda activate zip_fit
pip install --upgrade pip

git clone git@github.com:stair-lab/ZIP-FIT.git
cd ZIP-FIT
pip install -e ".[research]"
```

### 2. Install vLLM + EleutherAI Harness

```bash
pip install lm_eval[vllm]
# If you encounter version issues, pin vllm as needed:
# pip install vllm==0.6.4.post1
pip install antlr4-python3-runtime==4.11

pip list | grep -E "lm_eval|vllm|antlr4"
```

### 3. Install Lean (Via `elan`) & Mathlib4 Matching PyPantograph

PyPantograph's submodule is pinned to Lean 4.15.0; your local Mathlib4 **must** match that Lean version.

```bash
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y
export PATH="$HOME/.elan/bin:$PATH"

elan toolchain install leanprover/lean4:v4.15.0
elan default leanprover/lean4:v4.15.0
lean --version
lake --version

cd ~
git clone --branch releases/v4.15.0 https://github.com/leanprover-community/mathlib4.git mathlib4_15_0
cd ~/mathlib4_15_0
lake exe cache get
lake build
```

### 4. Clone & Install PyPantograph

```bash
cd ~
git clone --recurse-submodules git@github.com:lenianiva/PyPantograph.git
cd ~/PyPantograph
git submodule update --init --recursive --remote
cat src/lean-toolchain  # Expect: leanprover/lean4:v4.15.0

pip install poetry
poetry config virtualenvs.create false
poetry build
poetry install
pip install pexpect
python3 -m pantograph.server
```

Verify PyPantograph with local Mathlib4:
```bash
python -c "from pantograph import Server; server = Server(imports=['Init']); print(server)"
python -c "import os; from pantograph import Server; server = Server(imports=['Mathlib', 'Init'], project_path=os.path.expanduser('~/mathlib4_15_0'), timeout=300); print(server)"
```
