# Running an Open Model in Colab — Workora GenAI Internship (Task 3)

This repository completes **Task 3: Running an Open Model in Colab** using `Qwen/Qwen2.5-0.5B-Instruct` via Hugging Face `transformers`.

## Quick Launch in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay0779/workora-open-model-colab/blob/main/notebooks/open_model_colab_lab.ipynb)

Direct Colab URL:
`https://colab.research.google.com/github/akshay0779/workora-open-model-colab/blob/main/notebooks/open_model_colab_lab.ipynb`

## Repository Contents
- `notebooks/open_model_colab_lab.ipynb` — Google Colab notebook loading `Qwen/Qwen2.5-0.5B-Instruct`, running temperature experiments (`0.0`, `0.3`, `0.7`, `1.2`), testing JSON schema stability, and printing `CHECK` assertions.
- `src/generation_utils.py` — Reusable message formatting, JSON validation, and determinism-rate helpers.
- `tests/test_notebook_and_utils.py` — Unit tests validating notebook JSON structure, Python syntax of every cell, and helper utilities.

## Key Engineering Findings
1. **Greedy decoding (`temperature=0.0`, `do_sample=False`)** gives 100% repeatability across runs and maximizes structured JSON reliability on compact `0.5B` open models.
2. **Moderate sampling (`temperature=0.7`)** adds lexical variety for creative copywriting without severe coherence loss.
3. **High temperature (`temperature=1.2`)** raises tail-token sampling probability, increasing schema drift and markdown-fence wrapping on strict JSON tasks.

## Verify Locally
```bash
python -m unittest discover -s tests -v
```
