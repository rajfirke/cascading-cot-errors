#!/usr/bin/env python3
"""Pooled Cross-Run Analysis — Aggregate ALL MATH raw chain data.

Reads every raw_chains.json from all MATH experiment directories,
pools them into one massive dataset, and computes:
  1. Per-model pooled statistics (P(e|e)/P(e|c), Fisher, AR(1))
  2. Cross-model pooled aggregate (ALL chains together)
  3. Tier 1A permutation test on the pooled data
  4. Tier 1B difficulty stratification on the pooled data

This gives definitive, high-power numbers for the paper.

Usage:
    python analysis/pooled_analysis.py results/observational_math
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import fisher_exact, pearsonr


def load_all_math_chains(results_dir: Path) -> Dict[str, List[dict]]:
    """Load every raw_chains.json under ``results_dir``."""
    by_model: Dict[str, List[dict]] = defaultdict(list)
    seen_problem_ids: Dict[str, set] = defaultdict(set)

    if results_dir.exists():
        for raw_path in sorted(results_dir.rglob("raw_chains.json")):
            with open(raw_path) as f:
                chains = json.load(f)
            if not chains:
                continue

            model = raw_path.parent.name.replace("_", ":")
            for c in chains:
                pid = c.get("problem_id", "")
                if pid in seen_problem_ids[model]:
                    continue
                seen_problem_ids[model].add(pid)
                by_model[model].append(c)

    return dict(by_model)


def compute_cond_stats(error_sequences: List[np.ndarray]) -> Dict:
    a_err = a_corr = e_after_err = e_after_corr = 0
    for errors in error_sequences:
        for t in range(1, len(errors)):
            if errors[t - 1] == 1:
                a_err += 1
                e_after_err += int(errors[t])
            else:
                a_corr += 1
                e_after_corr += int(errors[t])

    p_ee = e_after_err / a_err if a_err > 0 else 0.0
    p_ec = e_after_corr / a_corr if a_corr > 0 else 0.0
    ratio = p_ee / p_ec if p_ec > 0 else float("inf")

    table = [[e_after_err, a_err - e_after_err],
             [e_after_corr, a_corr - e_after_corr]]
    odds_ratio, fisher_p = fisher_exact(table, alternative="greater")

    autocorr = {}
    all_steps = np.concatenate(error_sequences) if error_sequences else np.array([])
    for lag in range(1, 6):
        if len(all_steps) > lag + 10:
            x = all_steps[:-lag]
            y = all_steps[lag:]
            if np.std(x) > 0 and np.std(y) > 0:
                r, p = pearsonr(x, y)
                autocorr[lag] = {"r": float(r), "p": float(p), "n": len(x)}

    return {
        "p_ee": p_ee, "p_ec": p_ec, "ratio": ratio,
        "n_after_error": a_err, "n_after_correct": a_corr,
        "e_after_err": e_after_err, "e_after_corr": e_after_corr,
        "fisher_p": fisher_p, "odds_ratio": odds_ratio,
        "autocorrelation": autocorr,
    }


def permutation_test(
    error_sequences: List[np.ndarray], n_perm: int = 5000, seed: int = 42,
) -> Dict:
    observed = compute_cond_stats(error_sequences)
    obs_ratio = observed["ratio"]

    rng = np.random.RandomState(seed)
    null_ratios = []
    for _ in range(n_perm):
        perm = [rng.permutation(e).astype(np.float64) for e in error_sequences]
        r = compute_cond_stats(perm)
        null_ratios.append(r["ratio"])

    null_ratios = np.array(null_ratios)
    p_value = float(np.mean(null_ratios >= obs_ratio))

    return {
        "observed_ratio": obs_ratio,
        "null_mean": float(np.mean(null_ratios)),
        "null_95th": float(np.percentile(null_ratios, 95)),
        "null_99th": float(np.percentile(null_ratios, 99)),
        "p_value": p_value,
        "n_permutations": n_perm,
        "verdict": "PASS" if p_value < 0.05 else "FAIL",
    }


def stratified_analysis(chains: List[dict]) -> Dict:
    by_level: Dict[str, List[np.ndarray]] = defaultdict(list)
    for c in chains:
        level = c.get("level", c.get("metadata", {}).get("level", "unknown"))
        if not level:
            level = "unknown"
        by_level[level].append(np.array(c["error_vector"], dtype=np.float64))

    results = {}
    for level, seqs in sorted(by_level.items()):
        n_steps = sum(len(s) for s in seqs)
        n_errors = sum(int(s.sum()) for s in seqs)
        if len(seqs) < 3 or n_errors < 5:
            results[level] = {"n_chains": len(seqs), "verdict": "SKIP"}
            continue
        stats = compute_cond_stats(seqs)
        results[level] = {
            "n_chains": len(seqs),
            "n_steps": n_steps,
            "n_errors": n_errors,
            "error_rate": n_errors / n_steps,
            "p_ee": stats["p_ee"],
            "p_ec": stats["p_ec"],
            "ratio": stats["ratio"],
            "fisher_p": stats["fisher_p"],
            "significant": stats["fisher_p"] < 0.05,
        }
    return results


def main():
    ap = argparse.ArgumentParser(description="Pool raw_chains.json files and estimate R")
    ap.add_argument(
        "results_dir",
        type=str,
        help="Directory tree that contains one or more raw_chains.json files",
    )
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: <results_dir>/pooled_math_analysis.json)",
    )
    args = ap.parse_args()
    results_dir = Path(args.results_dir)

    print("=" * 72)
    print("  POOLED CROSS-RUN ANALYSIS — ALL MATH DATA")
    print("=" * 72)

    by_model = load_all_math_chains(results_dir)
    if not by_model:
        print("  ERROR: No MATH chain data found.")
        sys.exit(1)

    all_seqs = []
    all_chains = []
    grand_summary = []

    for model, chains in sorted(by_model.items()):
        seqs = [np.array(c["error_vector"], dtype=np.float64) for c in chains]
        n_steps = sum(len(s) for s in seqs)
        n_errors = sum(int(s.sum()) for s in seqs)

        stats = compute_cond_stats(seqs)

        print(f"\n{'─' * 72}")
        print(f"  {model}")
        print(f"  Chains: {len(chains)}  |  Steps: {n_steps}  |  "
              f"Errors: {n_errors}  |  Rate: {n_errors/n_steps:.3f}")
        print(f"  P(e|e) = {stats['p_ee']:.4f}  (n={stats['n_after_error']})")
        print(f"  P(e|c) = {stats['p_ec']:.4f}  (n={stats['n_after_correct']})")
        print(f"  Ratio  = {stats['ratio']:.3f}x")
        print(f"  Fisher p = {stats['fisher_p']:.2e}")
        if stats["autocorrelation"].get(1):
            ac = stats["autocorrelation"][1]
            print(f"  Autocorr lag-1: r={ac['r']:+.4f}  p={ac['p']:.2e}")

        grand_summary.append({
            "model": model,
            "n_chains": len(chains),
            "n_steps": n_steps,
            "n_errors": n_errors,
            "error_rate": n_errors / n_steps,
            "p_ee": stats["p_ee"],
            "p_ec": stats["p_ec"],
            "ratio": stats["ratio"],
            "fisher_p": stats["fisher_p"],
            "odds_ratio": stats["odds_ratio"],
            "autocorr_lag1": stats["autocorrelation"].get(1, {}),
        })

        all_seqs.extend(seqs)
        all_chains.extend(chains)

    # Grand pooled analysis
    print(f"\n{'═' * 72}")
    print(f"  GRAND POOLED (ALL {len(all_seqs)} CHAINS, ALL MODELS)")
    print(f"{'═' * 72}")

    total_steps = sum(len(s) for s in all_seqs)
    total_errors = sum(int(s.sum()) for s in all_seqs)
    pooled = compute_cond_stats(all_seqs)

    print(f"  Chains: {len(all_seqs)}  |  Steps: {total_steps}  |  "
          f"Errors: {total_errors}  |  Rate: {total_errors/total_steps:.3f}")
    print(f"\n  P(e|e) = {pooled['p_ee']:.4f}  (n={pooled['n_after_error']})")
    print(f"  P(e|c) = {pooled['p_ec']:.4f}  (n={pooled['n_after_correct']})")
    print(f"  Ratio  = {pooled['ratio']:.3f}x")
    print(f"  Fisher p = {pooled['fisher_p']:.2e}")

    for lag in range(1, 6):
        if lag in pooled["autocorrelation"]:
            ac = pooled["autocorrelation"][lag]
            sig = "***" if ac["p"] < 0.001 else "**" if ac["p"] < 0.01 else "*" if ac["p"] < 0.05 else ""
            print(f"  Autocorr lag-{lag}: r={ac['r']:+.4f}  p={ac['p']:.2e}  {sig}")

    # Pooled permutation test
    print(f"\n  ▶ Pooled permutation test (5000 permutations) ...")
    perm = permutation_test(all_seqs, n_perm=5000, seed=42)
    print(f"    Observed ratio: {perm['observed_ratio']:.3f}x")
    print(f"    Null mean:      {perm['null_mean']:.3f}x")
    print(f"    Null 95th:      {perm['null_95th']:.3f}x")
    print(f"    p-value:        {perm['p_value']:.6f}")
    print(f"    Verdict:        {perm['verdict']}")

    # Pooled difficulty stratification
    print(f"\n  ▶ Pooled difficulty stratification ...")
    strat = stratified_analysis(all_chains)
    for level, s in sorted(strat.items()):
        if "p_ee" in s:
            sig = "✓" if s["significant"] else "✗"
            print(f"    {level}: n={s['n_chains']},  "
                  f"P(e|e)={s['p_ee']:.3f},  P(e|c)={s['p_ec']:.3f},  "
                  f"ratio={s['ratio']:.2f}x,  p={s['fisher_p']:.2e}  {sig}")
        else:
            print(f"    {level}: {s.get('verdict', 'N/A')}")

    # Save
    out_path = Path(args.output) if args.output else results_dir / "pooled_math_analysis.json"
    output = {
        "per_model": grand_summary,
        "pooled": {
            "n_chains": len(all_seqs),
            "n_steps": total_steps,
            "n_errors": total_errors,
            "p_ee": pooled["p_ee"],
            "p_ec": pooled["p_ec"],
            "ratio": pooled["ratio"],
            "fisher_p": pooled["fisher_p"],
            "odds_ratio": pooled["odds_ratio"],
            "autocorrelation": pooled["autocorrelation"],
        },
        "pooled_permutation_test": perm,
        "pooled_stratification": {k: v for k, v in strat.items()},
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    print(f"\n  Saved: {out_path}")

    print(f"\n{'═' * 72}")
    if perm["verdict"] == "PASS":
        print(f"  POOLED VERDICT: PASS — {pooled['ratio']:.2f}x effect at p={perm['p_value']:.6f}")
    else:
        print(f"  POOLED VERDICT: FAIL — p={perm['p_value']:.4f}")
    print(f"{'═' * 72}")


if __name__ == "__main__":
    main()
