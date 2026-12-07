# Errors Cascade but Answers Survive

Raj Firke (Red Hat) · Dipesh Walte (Brainchain)

Code for measuring self-exciting step-level errors in chain-of-thought reasoning.
An error at one step raises the chance of an error at the next. The main statistic is

```
R = P(error_t | error_{t-1}) / P(error_t | correct_{t-1})
```

The fitting code compares three models of a binary error sequence: a constant-rate baseline, a logistic AR(1), and a discrete-time Hawkes process.

## What is in this repository

```
core/            Parsers, dataset loaders, step verifier, and the estimators
analysis/        Permutation tests, pooled estimates, PRM800K, plots
experiments/     Chain generation and error injection (need Ollama or an API)
run_analysis.py  Offline check on synthetic chains (no keys, no downloads)
```

This repository is code only. It does not include API keys, model weights, reasoning-chain dumps, or human annotation files. Benchmarks are downloaded by the scripts that need them.

## Setup

```bash
git clone https://github.com/rajfirke/cascading-cot-errors
cd cascading-cot-errors
pip install -r requirements.txt
```

Python 3.10+. `run_analysis.py` needs NumPy, SciPy, and Matplotlib. The dataset loaders also need `datasets`.

## Run the estimators with no GPU and no keys

```bash
python run_analysis.py
```

This draws synthetic self-exciting chains, fits the three models, runs the within-chain permutation test, and writes `results/mock/`. It should finish in about a minute. `R` on these chains is greater than 1.

## Run on real model traces

Local models go through [Ollama](https://ollama.com) at `http://localhost:11434`.

```bash
# Synthetic end-to-end path inside the experiment script
python experiments/observational_chains.py --mock --n_problems 80 --n_bootstrap 50

# GSM8K, one local model (downloads openai/gsm8k)
python experiments/observational_chains.py --dataset gsm8k --n_problems 50 --model qwen2.5:7b

# MATH Levels 4–5 with the local judge
python experiments/observational_chains.py \
  --dataset math --difficulty 4,5 --use_judge \
  --model qwen2.5:14b --n_problems 100 --n_permutations 1000

# Recompute R and the permutation test from saved raw_chains.json files
python analysis/primary_analysis.py results/observational_math
python analysis/pooled_analysis.py results/observational_math
```

### Error injection

Corrupts one arithmetic step in a correct chain and continues generation.

```bash
python experiments/error_injection.py \
  --model qwen2.5:14b --dataset math --difficulty 4,5 \
  --n_problems 60 --judge_model qwen2.5:14b \
  --output_dir results/injection
```

### Frontier APIs

Claude and Gemini are optional. Copy `.env.example` to `.env` and set your own values. `.env` is gitignored. The scripts read:

- `CLAUDE_API_URL`, `CLAUDE_MODEL_ID`, `CLAUDE_API_KEY`
- `GEMINI_API_URL`, `GEMINI_MODEL_ID`, `GEMINI_API_KEY`

```bash
python experiments/frontier_injection.py --provider claude --n_problems 30
python experiments/aime_frontier_observational.py --provider gemini --n_problems 30
```

The step judge for those runs is still a local Ollama model.

### PRM800K

Human step labels, no judge. The script downloads the public dataset when you run it.

```bash
python analysis/prm800k_analysis.py --max_chains 2000 --n_bootstrap 100
```

### Judge calibration

Needs `control_chains.json` files produced by `error_injection.py`, plus a local judge.

```bash
python experiments/judge_calibration.py --results_dir results --n_chains 40
```

## Layout

| Path | Role |
|---|---|
| `core/hawkes_fitter.py` | Poisson, AR(1), and Hawkes fits, plus R and permutation tests |
| `core/chain_parser.py` | Split a response into steps |
| `core/verifier.py` | Arithmetic checks and the Ollama judge |
| `core/data_utils.py` | GSM8K, MATH, BBH, and AIME 2026 loaders |
| `analysis/primary_analysis.py` | Within-chain permutation test on saved chains |
| `analysis/pooled_analysis.py` | Pool every `raw_chains.json` under a directory |
| `analysis/prm800k_analysis.py` | Same estimators on PRM800K human labels |
| `analysis/plots.py` | Diagnostic figures |
| `experiments/observational_chains.py` | Generate chains, or `--mock` |
| `experiments/error_injection.py` | Arithmetic operand injection |
| `experiments/frontier_injection.py` | Same injection through Claude or Gemini |
| `experiments/aime_frontier_observational.py` | AIME 2026 chains through Claude or Gemini |
| `experiments/judge_calibration.py` | Check whether the judge copies an earlier error label |

## Contact

Questions and extensions are welcome as issues on this repository.
