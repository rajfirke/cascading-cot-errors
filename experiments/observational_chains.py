#!/usr/bin/env python3
"""Hawkes Process Model of Reasoning Errors — Pilot Study.

Tests whether reasoning errors in LLM chains exhibit self-exciting
temporal dynamics (error cascades) using a discrete-time Hawkes process.

Usage
-----
    # MATH Level 4-5 with LLM judge (recommended)
    python observational_chains.py --dataset math --difficulty 4,5 --use_judge --n_problems 100 \
        --model llama3.2:3b,qwen2.5:7b,qwen2.5:14b

    # With permutation test
    python observational_chains.py --dataset math --difficulty 4,5 --use_judge --n_problems 100 \
        --model llama3.2:3b,qwen2.5:7b,qwen2.5:14b --n_permutations 1000

    # Quick test without Ollama
    python observational_chains.py --mock

    # GSM8K (original, for easy problems)
    python observational_chains.py --dataset gsm8k --n_problems 50 --model qwen2.5:7b
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── path setup for shared modules ────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import (
    ChainParser,
    GSM8KLoader,
    MATHLoader,
    BBHLoader,
    AIMELoader,
    ReasoningProblem,
    StepVerifier,
    extract_model_answer,
    check_answer,
)
from core.chain_parser import ReasoningChain

from core.hawkes_fitter import (
    AR1Result,
    HawkesResult,
    ModelComparison,
    bootstrap_branching_ratio,
    bootstrap_phi,
    compare_models,
    conditional_error_test,
    empirical_conditional_probs,
    fit_ar1,
    fit_hawkes,
    fit_poisson,
    lag_autocorrelation,
    permutation_test,
    simulate_hawkes,
)
from analysis.plots import generate_all_plots


# ── Ollama client ────────────────────────────────────────────────────

class OllamaClient:
    """Minimal Ollama client for chain-of-thought generation."""

    GSM8K_PROMPT = (
        "Solve the following math problem step by step.  Show your work "
        'clearly, writing every arithmetic step as "A op B = C".  '
        'End with "The answer is [NUMBER]".\n\n'
        "Problem: {problem}\n\nSolution:"
    )
    MATH_PROMPT = (
        "Solve the following math problem step by step. "
        "Number each step (Step 1, Step 2, ...). "
        "Show all reasoning and calculations clearly. "
        "For any arithmetic computation, write it as an equation. "
        "Put your final answer inside \\boxed{{}}.\n\n"
        "Problem: {problem}\n\nSolution:"
    )
    BBH_PROMPT = (
        "Solve the following reasoning problem step by step. "
        "Number each step (Step 1, Step 2, ...). "
        "Show all reasoning clearly. "
        "End with 'The answer is [LETTER]' where LETTER is your choice.\n\n"
        "{problem}\n\nSolution:"
    )

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        dataset: str = "gsm8k",
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.dataset = dataset

    def check(self) -> bool:
        import urllib.request
        import urllib.error

        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
                models = [m["name"] for m in data.get("models", [])]
                if any(self.model in m for m in models):
                    return True
                print(f"Model '{self.model}' not found. Available: {models}")
                return False
        except Exception as exc:
            print(f"Cannot reach Ollama at {self.base_url}: {exc}")
            return False

    def generate(self, problem: str) -> str:
        import urllib.request

        if self.dataset == "math":
            template = self.MATH_PROMPT
        elif self.dataset == "bbh":
            template = self.BBH_PROMPT
        else:
            template = self.GSM8K_PROMPT
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": template.format(problem=problem),
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode()).get("response", "")


# ── mock data generator ─────────────────────────────────────────────

TRUE_PARAMS = {"mu": -1.8, "alpha": 0.9, "beta": 0.6}


def generate_mock_data(
    n_chains: int = 80, seed: int = 42
) -> Tuple[List[np.ndarray], Dict]:
    """Simulate error sequences from a known Hawkes process."""
    seqs = simulate_hawkes(
        mu=TRUE_PARAMS["mu"],
        alpha=TRUE_PARAMS["alpha"],
        beta=TRUE_PARAMS["beta"],
        n_chains=n_chains,
        seed=seed,
    )
    info = {
        "true_mu": TRUE_PARAMS["mu"],
        "true_alpha": TRUE_PARAMS["alpha"],
        "true_beta": TRUE_PARAMS["beta"],
        "true_branching_ratio": (
            TRUE_PARAMS["alpha"]
            / (1 - TRUE_PARAMS["beta"])
        ),
        "n_chains": n_chains,
        "mean_length": float(np.mean([len(s) for s in seqs])),
        "mean_error_rate": float(
            np.mean([s.mean() for s in seqs])
        ),
    }
    return seqs, info


# ── live pipeline ────────────────────────────────────────────────────

def _atomic_save(data, path):
    """Write JSON atomically — tmp file then rename to avoid corruption."""
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, default=str)
    os.replace(tmp, str(path))


def collect_error_sequences(
    problems: List[ReasoningProblem],
    client: OllamaClient,
    parser: ChainParser,
    verifier: StepVerifier,
    verbose: bool = False,
    min_steps: int = 5,
    checkpoint_dir: Optional[Path] = None,
) -> Tuple[List[np.ndarray], List[ReasoningChain]]:
    """Generate chains via Ollama, parse, verify, return error vectors.

    If checkpoint_dir is set, saves progress after every chain and resumes
    from the last checkpoint on restart.
    """
    error_sequences: List[np.ndarray] = []
    parsed_chains: List[ReasoningChain] = []
    skipped_short = 0
    attempted_ids: set = set()

    ckpt_path = Path(checkpoint_dir) / "chains_partial.json" if checkpoint_dir else None

    if ckpt_path and ckpt_path.exists():
        with open(ckpt_path) as f:
            saved = json.load(f)
        for item in saved.get("chains", []):
            evec = np.array(item["error_vector"], dtype=np.float64)
            chain = ReasoningChain(
                problem_id=item["problem_id"],
                question=item["question"],
                response=item.get("response", ""),
                model_answer=item.get("model_answer"),
                gold_answer=item.get("gold_answer"),
                model_name=item.get("model_name", ""),
                steps=item.get("steps", []),
                n_steps=item.get("n_steps", 0),
                metadata=item.get("metadata", {}),
            )
            error_sequences.append(evec)
            parsed_chains.append(chain)
        attempted_ids = set(saved.get("attempted_ids", []))
        print(f"\n  Resumed {len(parsed_chains)} chains "
              f"({len(attempted_ids)} problems attempted) from checkpoint")

    n = len(problems)
    t0 = time.time()
    new_count = 0

    for i, prob in enumerate(problems):
        if prob.id in attempted_ids:
            continue

        done_so_far = len(attempted_ids) + new_count
        pct = (done_so_far + 1) / n * 100
        elapsed = time.time() - t0
        eta = elapsed / (new_count + 1) * (n - done_so_far - 1) if new_count > 0 else 0
        print(
            f"\r  [{done_so_far+1}/{n}] {pct:5.1f}%  "
            f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s",
            end="",
            flush=True,
        )

        try:
            response = client.generate(prob.question)
        except Exception as exc:
            if verbose:
                print(f"\n  [warn] Ollama error for {prob.id}: {exc}")
            new_count += 1
            continue

        model_answer = extract_model_answer(response)
        chain = parser.parse(
            problem_id=prob.id,
            question=prob.question,
            response=response,
            model_answer=model_answer,
            gold_answer=prob.answer,
            model_name=client.model,
        )
        chain.metadata = prob.metadata
        new_count += 1

        if chain.n_steps < min_steps:
            skipped_short += 1
            if ckpt_path:
                all_attempted = list(attempted_ids) + [prob.id]
                ckpt_data = {
                    "attempted_ids": all_attempted,
                    "chains": [_chain_to_dict(c, e) for c, e in
                               zip(parsed_chains, error_sequences)],
                }
                _atomic_save(ckpt_data, ckpt_path)
                attempted_ids.add(prob.id)
            continue

        evec = verifier.get_error_vector(chain)
        error_sequences.append(np.array(evec, dtype=np.float64))
        parsed_chains.append(chain)

        if ckpt_path:
            attempted_ids.add(prob.id)
            ckpt_data = {
                "attempted_ids": list(attempted_ids),
                "chains": [_chain_to_dict(c, e) for c, e in
                           zip(parsed_chains, error_sequences)],
            }
            _atomic_save(ckpt_data, ckpt_path)

    print(f"\n  (skipped {skipped_short} chains with < {min_steps} steps)")
    return error_sequences, parsed_chains


def _chain_to_dict(chain: ReasoningChain, evec: np.ndarray) -> dict:
    meta = chain.metadata if hasattr(chain, "metadata") and chain.metadata else {}
    return {
        "problem_id": chain.problem_id,
        "question": chain.question[:500],
        "response": chain.response[:5000],
        "model_answer": chain.model_answer,
        "gold_answer": chain.gold_answer,
        "model_name": chain.model_name,
        "steps": chain.steps,
        "n_steps": chain.n_steps,
        "metadata": meta,
        "error_vector": evec.tolist(),
    }


# ── fitting & analysis ───────────────────────────────────────────────

def run_fitting(
    error_sequences: List[np.ndarray],
    n_restarts: int,
    n_bootstrap: int,
    seed: int,
    model_name: str,
) -> Tuple[Optional[ModelComparison], Tuple[float, float], List[float]]:
    """Fit Hawkes + Poisson, bootstrap branching ratio."""

    print("\n[3/4] Fitting models ...")

    hawkes = fit_hawkes(error_sequences, n_restarts=n_restarts, seed=seed)
    poisson = fit_poisson(error_sequences)

    if hawkes is None or poisson is None:
        print("  [error] Insufficient data for model fitting.")
        return None, (np.nan, np.nan), []

    comparison = compare_models(hawkes, poisson)

    print(f"  Hawkes  :  μ={hawkes.mu:.3f}  α={hawkes.alpha:.3f}  β={hawkes.beta:.3f}")
    print(f"             n={hawkes.branching_ratio:.3f}  LL={hawkes.log_likelihood:.1f}")
    print(f"             AIC={hawkes.aic:.1f}  BIC={hawkes.bic:.1f}")
    print(f"  Poisson :  μ={poisson.mu:.3f}  rate={poisson.error_rate:.3f}")
    print(f"             LL={poisson.log_likelihood:.1f}  AIC={poisson.aic:.1f}  BIC={poisson.bic:.1f}")
    print(f"  ΔAIC={comparison.delta_aic:+.1f}  ΔBIC={comparison.delta_bic:+.1f}  "
          f"LR p={comparison.lr_p_value:.4f}")

    print(f"\n  Bootstrap ({n_bootstrap} resamples) ...")
    ci_lo, ci_hi, ratios = bootstrap_branching_ratio(
        error_sequences, n_bootstrap=n_bootstrap, seed=seed
    )
    if not np.isnan(ci_lo):
        print(f"  Branching ratio 95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
    else:
        print("  [warn] Bootstrap failed — too few converged fits.")

    return comparison, (ci_lo, ci_hi), ratios


# ── entry points ─────────────────────────────────────────────────────

def run_mock(args: argparse.Namespace) -> None:
    """Run the full pipeline on synthetic Hawkes data."""
    print("=" * 62)
    print("  HAWKES PROCESS PILOT — MOCK MODE (synthetic data)")
    print("=" * 62)

    n_chains = args.n_problems
    print(f"\n[1/4] Generating {n_chains} synthetic error chains ...")
    seqs, info = generate_mock_data(n_chains=n_chains, seed=args.seed)
    print(f"  True params: μ={info['true_mu']}, α={info['true_alpha']}, β={info['true_beta']}")
    print(f"  True branching ratio: {info['true_branching_ratio']:.3f}")
    print(f"  Mean chain length: {info['mean_length']:.1f}")
    print(f"  Mean error rate: {info['mean_error_rate']:.3f}")

    print("\n[2/4] (skipped — mock mode, no Ollama) ...")

    comparison, ci, ratios = run_fitting(
        seqs, args.n_restarts, args.n_bootstrap, args.seed, model_name="mock"
    )
    if comparison is None:
        return

    output_dir = Path(args.output_dir)
    generate_all_plots(seqs, comparison, ci, ratios, "mock", output_dir)

    print_final_summary(comparison, ci, info)


def run_single_model(
    model_name: str,
    problems: List[ReasoningProblem],
    args: argparse.Namespace,
) -> Optional[Dict]:
    """Run the full pipeline for a single Ollama model. Returns result dict or None."""
    print(f"\n{'─' * 62}")
    print(f"  MODEL: {model_name}")
    print(f"{'─' * 62}")

    dataset_name = getattr(args, "dataset", "gsm8k")
    temperature = getattr(args, "temperature", 0.0)
    min_steps = getattr(args, "min_steps", 5)
    use_judge = getattr(args, "use_judge", False)
    judge_model = getattr(args, "judge_model", "qwen2.5:14b")
    n_perms = getattr(args, "n_permutations", 0)

    if dataset_name in ("math", "bbh") and not use_judge:
        print(f"  [auto] {dataset_name.upper()} dataset requires LLM judge for step verification.")
        print(f"         Enabling judge with model={judge_model}")
        use_judge = True

    max_tokens = getattr(args, "max_tokens", 2048)
    client = OllamaClient(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        dataset=dataset_name,
    )
    if not client.check():
        print(f"  [skip] Model '{model_name}' not available in Ollama.")
        return None

    parser = ChainParser()
    verifier = StepVerifier(
        use_judge=use_judge,
        judge_model=judge_model,
    )
    ckpt_dir = Path(args.output_dir) / model_name.replace(":", "_")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seqs, chains = collect_error_sequences(
        problems, client, parser, verifier, min_steps=min_steps,
        checkpoint_dir=ckpt_dir,
    )

    max_chain_err = getattr(args, "max_chain_error_rate", 1.0)
    if max_chain_err < 1.0:
        before = len(seqs)
        keep = [(s, c) for s, c in zip(seqs, chains) if len(s) == 0 or s.mean() <= max_chain_err]
        if keep:
            seqs, chains = zip(*keep)
            seqs, chains = list(seqs), list(chains)
        else:
            seqs, chains = [], []
        n_removed = before - len(seqs)
        if n_removed > 0:
            print(f"  Filtered {n_removed} chains with step error rate > {max_chain_err:.0%}")

    n_total = sum(len(e) for e in seqs)
    n_errors = sum(int(e.sum()) for e in seqs)
    n_wrong_final = sum(1 for c in chains if c.gold_answer and c.model_answer
                        and not check_answer(c.model_answer, c.gold_answer))
    print(f"  Chains collected: {len(seqs)}  (filtered to >= {min_steps} steps)")
    print(f"  Total steps: {n_total}  |  Total errors: {n_errors}")
    if seqs:
        print(f"  Mean steps/chain: {n_total/len(seqs):.1f}")
    if n_total:
        print(f"  Step error rate: {n_errors/n_total:.3f}")
    print(f"  Wrong final answers: {n_wrong_final}/{len(chains)}")

    # ── Save raw chain data for offline re-analysis ────────────
    raw_output_dir = Path(args.output_dir) / model_name.replace(":", "_")
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    raw_chains_data = []
    for seq, chain in zip(seqs, chains):
        meta = chain.metadata if hasattr(chain, "metadata") and chain.metadata else {}
        raw_chains_data.append({
            "problem_id": chain.problem_id,
            "model": model_name,
            "question": chain.question[:200],
            "gold_answer": chain.gold_answer,
            "model_answer": chain.model_answer,
            "correct": bool(check_answer(chain.model_answer, chain.gold_answer))
                       if chain.model_answer and chain.gold_answer else False,
            "n_steps": int(len(seq)),
            "n_errors": int(seq.sum()),
            "error_vector": seq.tolist(),
            "level": meta.get("level", ""),
            "subject": meta.get("subject", meta.get("type", "")),
        })
    raw_path = raw_output_dir / "raw_chains.json"
    with open(raw_path, "w") as _rf:
        json.dump(raw_chains_data, _rf, indent=1, default=str)
    print(f"  Saved raw chain data: {raw_path} ({len(raw_chains_data)} chains)")

    if len(seqs) < 5:
        print(f"  [skip] Too few valid chains ({len(seqs)}). Need >= 5.")
        return None
    if n_errors < 10:
        print(f"  [skip] Too few errors ({n_errors}). Need >= 10 for Hawkes MLE.")
        return None

    comparison, ci, ratios = run_fitting(
        seqs, args.n_restarts, args.n_bootstrap, args.seed, model_name
    )
    if comparison is None:
        print("  [skip] Hawkes fitting failed.")
        return None

    perm_result = None
    if n_perms > 0:
        print(f"\n  Permutation test ({n_perms} permutations) ...")
        perm_result = permutation_test(seqs, n_permutations=n_perms, seed=args.seed)
        if perm_result["p_value"] is not None:
            print(f"  Observed n = {perm_result['observed_n']:.3f}")
            print(f"  Null mean = {perm_result['null_mean']:.3f},  95th = {perm_result['null_95th']:.3f}")
            print(f"  Permutation p-value = {perm_result['p_value']:.4f}")
        else:
            print("  [warn] Permutation test inconclusive.")

    # ── AR(1) model (avoids β boundary) ─────────────────────────
    from scipy.stats import chi2 as chi2_dist

    ar1_result = None
    phi_ci = (np.nan, np.nan)
    phi_samples = []
    poisson = comparison.poisson

    print(f"\n  Fitting AR(1) model ...")
    ar1_result = fit_ar1(seqs, n_restarts=args.n_restarts, seed=args.seed)
    if ar1_result is not None:
        print(f"  AR(1)   :  μ={ar1_result.mu:.3f}  φ={ar1_result.phi:.3f}")
        print(f"             LL={ar1_result.log_likelihood:.1f}  AIC={ar1_result.aic:.1f}")

        d_aic_ar1 = poisson.aic - ar1_result.aic
        lr_ar1 = max(-2 * (poisson.log_likelihood - ar1_result.log_likelihood), 0)
        p_ar1 = float(1 - chi2_dist.cdf(lr_ar1, 1))
        print(f"  AR(1) vs Poisson:  ΔAIC={d_aic_ar1:+.1f}  LR χ²={lr_ar1:.2f}  p={p_ar1:.6f}")

        d_aic_h_ar1 = ar1_result.aic - comparison.hawkes.aic
        lr_h_ar1 = max(-2 * (ar1_result.log_likelihood - comparison.hawkes.log_likelihood), 0)
        p_h_ar1 = float(1 - chi2_dist.cdf(lr_h_ar1, 1))
        print(f"  Hawkes vs AR(1):   ΔAIC={d_aic_h_ar1:+.1f}  LR χ²={lr_h_ar1:.2f}  p={p_h_ar1:.6f}")

        n_boot = getattr(args, "n_bootstrap", 500)
        print(f"\n  Bootstrap CI for φ ({n_boot} resamples) ...")
        phi_ci_lo, phi_ci_hi, phi_samples = bootstrap_phi(
            seqs, n_bootstrap=n_boot, seed=args.seed,
        )
        phi_ci = (phi_ci_lo, phi_ci_hi)
        if not np.isnan(phi_ci_lo):
            print(f"  φ = {ar1_result.phi:.3f}  95% CI [{phi_ci_lo:.3f}, {phi_ci_hi:.3f}]")
        else:
            print("  [warn] Bootstrap for φ failed — too few converged fits.")

    # ── Non-parametric tests ──────────────────────────────────
    print(f"\n  Non-parametric conditional error test ...")
    cond_result = conditional_error_test(seqs)
    p_ee = cond_result["p_error_given_prev_error"]
    p_ec = cond_result["p_error_given_prev_correct"]
    print(f"  P(error | prev error)   = {p_ee:.4f}  (n={cond_result['n_after_error']})")
    print(f"  P(error | prev correct) = {p_ec:.4f}  (n={cond_result['n_after_correct']})")
    print(f"  Ratio = {cond_result['ratio']:.2f}x")
    print(f"  Fisher exact (one-sided) p = {cond_result['fisher_p_value']:.6f}")

    print(f"\n  Autocorrelation (lags 1-5) ...")
    autocorr_result = lag_autocorrelation(seqs, max_lag=5)
    for lag, vals in sorted(autocorr_result.items()):
        sig = " ***" if vals["p_value"] < 0.001 else (" **" if vals["p_value"] < 0.01 else (" *" if vals["p_value"] < 0.05 else ""))
        print(f"    Lag {lag}: r={vals['correlation']:+.4f}  p={vals['p_value']:.4f}{sig}  (n={vals['n_pairs']})")

    # ── Plots & save ──────────────────────────────────────────
    output_dir = Path(args.output_dir) / model_name.replace(":", "_")
    generate_all_plots(seqs, comparison, ci, ratios, model_name, output_dir)

    print_final_summary(comparison, ci)

    result = {
        "model": model_name,
        "dataset": dataset_name,
        "temperature": temperature,
        "use_judge": use_judge,
        "n_chains": len(seqs),
        "n_steps": n_total,
        "n_errors": n_errors,
        "error_rate": n_errors / n_total if n_total else 0,
        "wrong_final_answers": n_wrong_final,
        # Hawkes model
        "hawkes_branching_ratio": comparison.hawkes.branching_ratio,
        "hawkes_ci_lo": ci[0],
        "hawkes_ci_hi": ci[1],
        "hawkes_mu": comparison.hawkes.mu,
        "hawkes_alpha": comparison.hawkes.alpha,
        "hawkes_beta": comparison.hawkes.beta,
        "hawkes_delta_aic": comparison.delta_aic,
        "hawkes_lr_p": comparison.lr_p_value,
        "hawkes_preferred": comparison.preferred_by_aic,
        # AR(1) model
        "ar1_mu": ar1_result.mu if ar1_result else None,
        "ar1_phi": ar1_result.phi if ar1_result else None,
        "ar1_aic": ar1_result.aic if ar1_result else None,
        "ar1_delta_aic_vs_poisson": float(d_aic_ar1) if ar1_result else None,
        "ar1_lr_p_vs_poisson": float(p_ar1) if ar1_result else None,
        "ar1_phi_ci_lo": phi_ci[0],
        "ar1_phi_ci_hi": phi_ci[1],
        # Non-parametric
        "cond_p_error_given_error": p_ee,
        "cond_p_error_given_correct": p_ec,
        "cond_ratio": cond_result["ratio"],
        "cond_fisher_p": cond_result["fisher_p_value"],
        "cond_odds_ratio": cond_result["odds_ratio"],
        # Autocorrelation
        "autocorr_lag1": autocorr_result.get(1, {}).get("correlation"),
        "autocorr_lag1_p": autocorr_result.get(1, {}).get("p_value"),
    }
    if perm_result and perm_result["p_value"] is not None:
        result["perm_p_value"] = perm_result["p_value"]
        result["perm_null_95th"] = perm_result["null_95th"]

    # Save extended per-model JSON
    ext_summary = {**result, "autocorrelation": autocorr_result, "conditional_test": cond_result}
    ext_path = output_dir / "extended_summary.json"
    ext_path.parent.mkdir(parents=True, exist_ok=True)
    import json as _json
    with open(ext_path, "w") as _f:
        _json.dump(ext_summary, _f, indent=2, default=str)
    print(f"  Saved: {ext_path}")

    return result


def run_live(args: argparse.Namespace) -> None:
    """Run the full pipeline with Ollama (supports multiple models)."""
    model_names = [m.strip() for m in args.model.split(",")]
    label = ", ".join(model_names)
    ds = args.dataset.upper()
    diff_str = f" L{args.difficulty}" if args.difficulty and args.dataset == "math" else ""
    print("=" * 62)
    print(f"  HAWKES PROCESS PILOT — {ds}{diff_str} — T={args.temperature}")
    print(f"  Models: {label}")
    if args.use_judge:
        print(f"  Judge: {args.judge_model}")
    print("=" * 62)

    difficulty = None
    if args.difficulty and args.dataset == "math":
        difficulty = [int(d) for d in args.difficulty.split(",")]

    print(f"\n[1/4] Loading {ds}{diff_str} ({args.n_problems} problems) ...")
    if args.dataset == "math":
        loader = MATHLoader()
        problems = loader.load(split="test", n_samples=args.n_problems, difficulty=difficulty, seed=args.seed)
    elif args.dataset == "bbh":
        loader = BBHLoader()
        problems = loader.load(split="test", n_samples=args.n_problems, subtask=args.bbh_subtask, seed=args.seed)
    elif args.dataset == "aime2026":
        loader = AIMELoader()
        problems = loader.load(split="train", n_samples=args.n_problems, seed=args.seed)
    else:
        loader = GSM8KLoader()
        problems = loader.load(split="test", n_samples=args.n_problems, seed=args.seed)
    print(f"  Loaded {len(problems)} problems (dataset={problems[0].dataset})")
    if problems[0].metadata.get("subject"):
        subjects = {}
        for p in problems:
            s = p.metadata.get("subject", "?")
            subjects[s] = subjects.get(s, 0) + 1
        print(f"  Subjects: {dict(sorted(subjects.items(), key=lambda x: -x[1]))}")

    print(f"\n[2/4] Generating chains & fitting per model ...")

    all_results = []
    for model_name in model_names:
        result = run_single_model(model_name, problems, args)
        if result is not None:
            all_results.append(result)

    if not all_results:
        print("\n  [error] No models produced valid results.")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(all_results) > 1:
        print_cross_model_summary(all_results)
        save_cross_model_summary(all_results, output_dir)


def print_cross_model_summary(results: List[Dict]) -> None:
    """Print a comparative table across all models."""
    print("\n" + "=" * 78)
    print("  CROSS-MODEL COMPARISON")
    print("=" * 78)

    print("\n  ── Non-parametric: Conditional Error Probability ──")
    print(f"  {'Model':<20} {'P(e|e)':<10} {'P(e|c)':<10} {'Ratio':<8} {'Fisher p':<12} {'Sig?'}")
    print("  " + "─" * 68)
    for r in results:
        p_ee = r.get("cond_p_error_given_error", 0)
        p_ec = r.get("cond_p_error_given_correct", 0)
        ratio = r.get("cond_ratio", 0)
        fp = r.get("cond_fisher_p", 1)
        sig = "***" if fp < 0.001 else ("**" if fp < 0.01 else ("*" if fp < 0.05 else ""))
        print(f"  {r['model']:<20} {p_ee:<10.4f} {p_ec:<10.4f} {ratio:<8.2f} {fp:<12.6f} {sig}")

    print("\n  ── Parametric: AR(1) Model ──")
    print(f"  {'Model':<20} {'φ':<8} {'φ CI':<18} {'ΔAIC':<10} {'LR p':<12}")
    print("  " + "─" * 68)
    for r in results:
        phi = r.get("ar1_phi")
        ci_lo = r.get("ar1_phi_ci_lo", np.nan)
        ci_hi = r.get("ar1_phi_ci_hi", np.nan)
        daic = r.get("ar1_delta_aic_vs_poisson", 0)
        lrp = r.get("ar1_lr_p_vs_poisson", 1)
        ci_str = f"[{ci_lo:.3f}, {ci_hi:.3f}]" if phi is not None and not np.isnan(ci_lo) else "[N/A]"
        phi_str = f"{phi:.3f}" if phi is not None else "N/A"
        print(f"  {r['model']:<20} {phi_str:<8} {ci_str:<18} {daic:<+10.1f} {lrp:<12.6f}")

    print("\n  ── Full Hawkes (3-param, for reference) ──")
    print(f"  {'Model':<20} {'α':<8} {'β':<8} {'n':<10} {'ΔAIC':<10} {'β boundary?'}")
    print("  " + "─" * 68)
    for r in results:
        alpha = r.get("hawkes_alpha", 0)
        beta = r.get("hawkes_beta", 0)
        n = r.get("hawkes_branching_ratio", 0)
        daic = r.get("hawkes_delta_aic", 0)
        boundary = "YES ⚠" if beta < 0.001 or beta > 0.999 else "no"
        print(f"  {r['model']:<20} {alpha:<8.3f} {beta:<8.4f} {n:<10.3f} {daic:<+10.1f} {boundary}")

    print("=" * 78)


def save_cross_model_summary(results: List[Dict], output_dir: Path) -> None:
    """Save cross-model comparison as JSON."""
    class _Enc(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.floating, np.integer)):
                return float(o)
            return super().default(o)

    path = output_dir / "cross_model_summary.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, cls=_Enc)
    print(f"  Saved cross-model summary → {path}")


# ── summary printing ─────────────────────────────────────────────────

def print_final_summary(
    comparison: ModelComparison,
    ci: Tuple[float, float],
    mock_info: Optional[Dict] = None,
) -> None:
    h = comparison.hawkes
    p = comparison.poisson
    print("\n" + "=" * 62)
    print("  SUMMARY")
    print("=" * 62)

    if mock_info:
        true_n = mock_info["true_branching_ratio"]
        print(f"\n  Parameter recovery (mock):")
        print(f"    μ   : true={mock_info['true_mu']:.3f}  fitted={h.mu:.3f}")
        print(f"    α   : true={mock_info['true_alpha']:.3f}  fitted={h.alpha:.3f}")
        print(f"    β   : true={mock_info['true_beta']:.3f}  fitted={h.beta:.3f}")
        print(f"    n   : true={true_n:.3f}  fitted={h.branching_ratio:.3f}")

    preferred = comparison.preferred_by_aic
    n_str = f"{h.branching_ratio:.3f}"
    ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if not np.isnan(ci[0]) else "[N/A]"

    criticality = "supercritical (errors cascade)" if h.branching_ratio >= 1 else "subcritical (errors decay)"

    print(f"\n  Branching ratio:  n = {n_str}  95% CI {ci_str}")
    print(f"  Interpretation:   {criticality}")
    print(f"\n  Model comparison:")
    print(f"    ΔAIC = {comparison.delta_aic:+.1f}  →  {comparison.preferred_by_aic} preferred")
    print(f"    ΔBIC = {comparison.delta_bic:+.1f}  →  {comparison.preferred_by_bic} preferred")
    print(f"    LR test p-value = {comparison.lr_p_value:.4f}")
    print(f"\n  Conclusion: The {preferred} model is preferred by AIC.")
    if preferred == "hawkes":
        print("  → Reasoning errors show significant self-excitation.")
    else:
        print("  → No strong evidence of error cascading beyond baseline rate.")
    print("=" * 62)


# ── CLI ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Hawkes Process Model of Reasoning Errors — Pilot"
    )
    ap.add_argument(
        "--n_problems", type=int, default=50,
        help="Number of GSM8K problems (default: 50)",
    )
    ap.add_argument(
        "--model", type=str, default="qwen2.5:7b",
        help="Ollama model name(s), comma-separated for multi-model (default: qwen2.5:7b)",
    )
    ap.add_argument(
        "--dataset", type=str, default="gsm8k", choices=["gsm8k", "math", "bbh", "aime2026"],
        help="Dataset to use (default: gsm8k)",
    )
    ap.add_argument(
        "--difficulty", type=str, default=None,
        help="MATH difficulty levels, comma-separated (e.g., '4,5'). Only for --dataset math",
    )
    ap.add_argument(
        "--bbh_subtask", type=str, default="logical_deduction_seven_objects",
        help="BBH subtask (default: logical_deduction_seven_objects)",
    )
    ap.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature (default: 0.0 = greedy)",
    )
    ap.add_argument(
        "--min_steps", type=int, default=5,
        help="Minimum chain length to include (default: 5)",
    )
    ap.add_argument(
        "--use_judge", action="store_true",
        help="Enable LLM-as-judge step verification (Tier 2)",
    )
    ap.add_argument(
        "--judge_model", type=str, default="qwen2.5:14b",
        help="Ollama model for LLM-as-judge (default: qwen2.5:14b)",
    )
    ap.add_argument(
        "--n_permutations", type=int, default=0,
        help="Permutation test iterations. 0 = skip (default: 0). Recommended: 1000",
    )
    ap.add_argument("--mock", action="store_true", help="Use synthetic Hawkes data")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument(
        "--n_bootstrap", type=int, default=500,
        help="Bootstrap resamples for branching-ratio CI (default: 500)",
    )
    ap.add_argument(
        "--n_restarts", type=int, default=10,
        help="MLE random restarts (default: 10)",
    )
    ap.add_argument(
        "--output_dir", type=str, default="results",
        help="Output directory for plots and JSON (default: results)",
    )
    ap.add_argument(
        "--max_tokens", type=int, default=2048,
        help="Max tokens for LLM generation (default: 2048)",
    )
    ap.add_argument(
        "--max_chain_error_rate", type=float, default=1.0,
        help="Filter chains with step error rate above this (default: 1.0 = no filter). 0.5 recommended.",
    )
    args = ap.parse_args()

    if args.mock:
        run_mock(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
