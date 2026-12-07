#!/usr/bin/env python3
"""Offline check that the estimators run.

Simulates self-exciting error chains, fits the Poisson, AR(1), and Hawkes
models, and writes plots under results/mock/. No API keys, no model calls,
and no downloaded datasets.

Usage:
    python run_analysis.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import RANDOM_SEED, RESULTS_DIR
from core.chain_parser import ChainParser
from core.hawkes_fitter import (
    bootstrap_branching_ratio,
    compare_ar1_vs_poisson,
    compare_models,
    conditional_error_test,
    fit_ar1,
    fit_hawkes,
    fit_poisson,
    simulate_hawkes,
)
from core.verifier import check_answer, extract_model_answer
from analysis.plots import generate_all_plots
from analysis.primary_analysis import run_primary_analysis
from experiments.error_injection import inject_error_in_step


def _check_parsing() -> None:
    response = (
        "Step 1: Start with 6.\n"
        "Step 2: Add 4 to get 10.\n"
        "Step 3: The answer is 10.\n"
    )
    chain = ChainParser().parse("demo", "What is 6 + 4?", response, model_name="demo")
    if chain.n_steps < 3:
        raise SystemExit(f"Chain parser returned {chain.n_steps} steps, expected at least 3.")
    answer = extract_model_answer(response)
    if not check_answer(answer, "10"):
        raise SystemExit(f"Answer check failed for extracted answer {answer!r}.")

    original = "Step 2: 12 + 7 = 19"
    corrupted = inject_error_in_step(original)
    if corrupted == original:
        raise SystemExit("Error injector did not change the step.")


def _write_raw_chains(seqs, out_dir: Path) -> None:
    chains = []
    for i, seq in enumerate(seqs):
        chains.append({
            "problem_id": f"synthetic_{i}",
            "model": "synthetic",
            "level": "Level 4" if i % 2 == 0 else "Level 5",
            "n_steps": int(len(seq)),
            "n_errors": int(seq.sum()),
            "error_vector": [int(x) for x in seq],
        })
    model_dir = out_dir / "synthetic"
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "raw_chains.json", "w") as f:
        json.dump(chains, f)


def main() -> None:
    print("Self-excitation estimator check (synthetic chains, no APIs)")
    _check_parsing()
    print("  parser and error injector: ok")

    seqs = simulate_hawkes(
        mu=-1.5, alpha=1.2, beta=0.45,
        n_chains=80, seed=RANDOM_SEED,
    )
    cond = conditional_error_test(seqs)
    print(f"  R = P(e|e)/P(e|c) = {cond['ratio']:.3f}  Fisher p = {cond['fisher_p_value']:.3g}")
    if not (cond["ratio"] > 1.0):
        raise SystemExit("Synthetic self-exciting chains did not produce R > 1.")

    poisson = fit_poisson(seqs)
    ar1 = fit_ar1(seqs, n_restarts=5, seed=RANDOM_SEED)
    hawkes = fit_hawkes(seqs, n_restarts=5, seed=RANDOM_SEED)
    if poisson is None or ar1 is None or hawkes is None:
        raise SystemExit("Model fit returned None.")
    ar1_cmp = compare_ar1_vs_poisson(ar1, poisson)
    hawkes_cmp = compare_models(hawkes, poisson)
    print(f"  AR(1) phi = {ar1.phi:.3f}  preferred = {ar1_cmp['preferred']}")
    print(f"  Hawkes branching ratio = {hawkes.branching_ratio:.3f}")
    if ar1.phi <= 0:
        raise SystemExit("AR(1) phi was not positive on self-exciting data.")

    ci_lo, ci_hi, ratios = bootstrap_branching_ratio(
        seqs, n_bootstrap=12, seed=RANDOM_SEED,
    )
    out_dir = RESULTS_DIR / "mock"
    generate_all_plots(seqs, hawkes_cmp, (ci_lo, ci_hi), ratios, "synthetic", out_dir)

    raw_dir = RESULTS_DIR / "synthetic_raw"
    _write_raw_chains(seqs, raw_dir)
    primary = run_primary_analysis(raw_dir, n_permutations=200, seed=RANDOM_SEED)
    if primary.get("_verdict") not in {"SIGNIFICANT", "CONDITIONAL"}:
        raise SystemExit(f"Permutation analysis did not detect dependence: {primary.get('_verdict')}")

    print(f"\nWrote {out_dir / 'summary.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
