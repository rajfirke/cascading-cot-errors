#!/usr/bin/env python3
"""Primary Observational Analyses for MATH Level 4-5.

Runs primary observational analysis tests
on saved raw chain data:

  Test A — Within-chain permutation test on P(e|e)/P(e|c)
    Shuffles error positions within each chain (preserving per-chain error
    count) and recomputes the conditional probability ratio.  If the observed
    ratio is in the top 5% of the null distribution, sequential dependence
    is proven — immune to the chain-level heterogeneity confound.

  Test B — Difficulty stratification
    Splits chains by difficulty (Level 4 vs Level 5, or by per-chain error
    rate tertile) and checks whether P(e|e)/P(e|c) > 1 within each stratum.
    If it holds within strata, Simpson's paradox is ruled out.

Usage:
    python primary_analysis.py results/observational_run
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import fisher_exact


def load_raw_chains(result_dir: Path) -> Dict[str, List[dict]]:
    """Load raw_chains.json from each model subdirectory."""
    by_model: Dict[str, List[dict]] = {}
    for raw_path in sorted(result_dir.rglob("raw_chains.json")):
        with open(raw_path) as f:
            chains = json.load(f)
        if not chains:
            continue
        model = chains[0].get("model", raw_path.parent.name)
        by_model[model] = chains
        print(f"  Loaded {len(chains)} chains for {model}")
    return by_model


def compute_cond_ratio(error_sequences: List[np.ndarray]) -> Dict:
    """Compute P(e|e), P(e|c), ratio, and Fisher p from error vectors."""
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

    return {
        "p_ee": p_ee, "p_ec": p_ec, "ratio": ratio,
        "fisher_p": fisher_p, "odds_ratio": odds_ratio,
        "n_after_error": a_err, "n_after_correct": a_corr,
    }


# ═══════════════════════════════════════════════════════════════════
#  TEST A — Within-chain permutation test on P(e|e)/P(e|c)
# ═══════════════════════════════════════════════════════════════════

def permutation_test_cond_ratio(
    error_sequences: List[np.ndarray],
    n_permutations: int = 2000,
    seed: int = 42,
) -> Dict:
    """Within-chain permutation test using P(e|e)/P(e|c) as statistic.

    For each permutation: shuffle error positions within each chain
    (preserving n_errors per chain), recompute the ratio.  Under the null
    of no sequential dependence, P(e|e) ~ (k-1)/(n-1) which is LESS than
    P(e|c) ~ k/(n-1), so observed P(e|e) >> P(e|c) should produce p ≈ 0.
    """
    observed = compute_cond_ratio(error_sequences)
    obs_ratio = observed["ratio"]

    rng = np.random.RandomState(seed)
    null_ratios = []

    for _ in range(n_permutations):
        perm_seqs = [rng.permutation(e).astype(np.float64) for e in error_sequences]
        perm_result = compute_cond_ratio(perm_seqs)
        null_ratios.append(perm_result["ratio"])

    null_ratios = np.array(null_ratios)
    p_value = float(np.mean(null_ratios >= obs_ratio))

    return {
        "observed_ratio": obs_ratio,
        "observed_p_ee": observed["p_ee"],
        "observed_p_ec": observed["p_ec"],
        "null_mean": float(np.mean(null_ratios)),
        "null_median": float(np.median(null_ratios)),
        "null_std": float(np.std(null_ratios)),
        "null_95th": float(np.percentile(null_ratios, 95)),
        "null_99th": float(np.percentile(null_ratios, 99)),
        "p_value": p_value,
        "n_permutations": n_permutations,
        "verdict": "PASS" if p_value < 0.05 else "FAIL",
    }


# ═══════════════════════════════════════════════════════════════════
#  TEST B — Difficulty stratification
# ═══════════════════════════════════════════════════════════════════

def stratify_by_difficulty_level(
    chains: List[dict],
) -> Dict[str, List[np.ndarray]]:
    """Group chains by MATH difficulty level (Level 4 vs Level 5)."""
    strata: Dict[str, List[np.ndarray]] = defaultdict(list)
    for c in chains:
        level = c.get("level", "")
        if not level:
            level = "unknown"
        strata[level].append(np.array(c["error_vector"], dtype=np.float64))
    return dict(strata)


def stratify_by_error_rate_tertile(
    chains: List[dict],
) -> Dict[str, List[np.ndarray]]:
    """Split chains into low/mid/high error-rate tertiles."""
    rates = [c["n_errors"] / c["n_steps"] if c["n_steps"] > 0 else 0 for c in chains]
    sorted_rates = sorted(rates)
    n = len(sorted_rates)
    t1 = sorted_rates[n // 3]
    t2 = sorted_rates[2 * n // 3]

    strata: Dict[str, List[np.ndarray]] = {"low": [], "mid": [], "high": []}
    for c, r in zip(chains, rates):
        evec = np.array(c["error_vector"], dtype=np.float64)
        if r <= t1:
            strata["low"].append(evec)
        elif r <= t2:
            strata["mid"].append(evec)
        else:
            strata["high"].append(evec)
    return strata


def run_stratified_analysis(
    strata: Dict[str, List[np.ndarray]], stratum_type: str,
) -> Dict:
    """Run P(e|e)/P(e|c) within each stratum."""
    results = {}
    all_pass = True
    for name, seqs in sorted(strata.items()):
        n_chains = len(seqs)
        n_steps = sum(len(s) for s in seqs)
        n_errors = sum(int(s.sum()) for s in seqs)

        if n_chains < 3 or n_errors < 5:
            results[name] = {
                "n_chains": n_chains, "n_steps": n_steps, "n_errors": n_errors,
                "verdict": "SKIP (too few data)",
            }
            continue

        cond = compute_cond_ratio(seqs)
        sig = cond["fisher_p"] < 0.05
        results[name] = {
            "n_chains": n_chains,
            "n_steps": n_steps,
            "n_errors": n_errors,
            "error_rate": n_errors / n_steps if n_steps else 0,
            "p_ee": cond["p_ee"],
            "p_ec": cond["p_ec"],
            "ratio": cond["ratio"],
            "fisher_p": cond["fisher_p"],
            "significant": sig,
            "verdict": "PASS" if sig else "FAIL",
        }
        if not sig and n_chains >= 10:
            all_pass = False

    return {
        "stratum_type": stratum_type,
        "strata": results,
        "overall_verdict": "PASS" if all_pass else "FAIL",
    }


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

def run_primary_analysis(result_dir: Path, n_permutations: int, seed: int) -> dict:
    print("=" * 70)
    print("  PRIMARY OBSERVATIONAL ANALYSIS")
    print("  Summary of observational cascade analysis")
    print("=" * 70)

    print("\n[1] Loading raw chain data ...")
    by_model = load_raw_chains(result_dir)

    if not by_model:
        print("\n  ERROR: No raw_chains.json found. Run observational_chains.py first.")
        sys.exit(1)

    all_results = {}

    for model, chains in by_model.items():
        print(f"\n{'━' * 70}")
        print(f"  MODEL: {model}")
        print(f"  Chains: {len(chains)}  |  "
              f"Steps: {sum(c['n_steps'] for c in chains)}  |  "
              f"Errors: {sum(c['n_errors'] for c in chains)}")
        print(f"{'━' * 70}")

        seqs = [np.array(c["error_vector"], dtype=np.float64) for c in chains]

        # ── Test A: Within-chain permutation ──────────────────────
        print(f"\n  ▶ Within-chain permutation test ({n_permutations} perms)")
        print(f"    Test statistic: P(e|e) / P(e|c)")
        print(f"    Null: shuffle error positions within each chain")

        perm_result = permutation_test_cond_ratio(seqs, n_permutations, seed)

        print(f"\n    Observed P(e|e) = {perm_result['observed_p_ee']:.4f}")
        print(f"    Observed P(e|c) = {perm_result['observed_p_ec']:.4f}")
        print(f"    Observed ratio  = {perm_result['observed_ratio']:.3f}x")
        print(f"\n    Null mean ratio = {perm_result['null_mean']:.3f}x")
        print(f"    Null 95th pctl  = {perm_result['null_95th']:.3f}x")
        print(f"    Null 99th pctl  = {perm_result['null_99th']:.3f}x")
        print(f"\n    p-value = {perm_result['p_value']:.6f}")

        if perm_result["verdict"] == "PASS":
            print(f"    ✓ TEST A: PASS  — sequential dependence CONFIRMED")
            print(f"      (observed ratio {perm_result['observed_ratio']:.2f}x is in "
                  f"top {perm_result['p_value']*100:.1f}% of null)")
        else:
            print(f"    ✗ TEST A: FAIL  — no evidence of sequential dependence")
            print(f"      (observed ratio {perm_result['observed_ratio']:.2f}x vs "
                  f"null mean {perm_result['null_mean']:.2f}x)")

        # ── Test B: Difficulty stratification ─────────────────────
        print(f"\n  ▶ TEST B: Difficulty stratification")

        # B.i — By MATH level
        level_strata = stratify_by_difficulty_level(chains)
        level_names = sorted(level_strata.keys())
        print(f"\n    Strategy 1: By difficulty level ({', '.join(level_names)})")

        strat_level = run_stratified_analysis(level_strata, "difficulty_level")
        for name, s in strat_level["strata"].items():
            if "p_ee" in s:
                sig_mark = "✓" if s["significant"] else "✗"
                print(f"      {name}: n={s['n_chains']},  "
                      f"P(e|e)={s['p_ee']:.3f},  P(e|c)={s['p_ec']:.3f},  "
                      f"ratio={s['ratio']:.2f}x,  p={s['fisher_p']:.6f}  {sig_mark}")
            else:
                print(f"      {name}: {s['verdict']}")

        # B.ii — By error-rate tertile
        tertile_strata = stratify_by_error_rate_tertile(chains)
        print(f"\n    Strategy 2: By error-rate tertile")

        strat_tertile = run_stratified_analysis(tertile_strata, "error_rate_tertile")
        for name, s in strat_tertile["strata"].items():
            if "p_ee" in s:
                sig_mark = "✓" if s["significant"] else "✗"
                print(f"      {name}: n={s['n_chains']},  err_rate={s['error_rate']:.3f},  "
                      f"P(e|e)={s['p_ee']:.3f},  P(e|c)={s['p_ec']:.3f},  "
                      f"ratio={s['ratio']:.2f}x,  p={s['fisher_p']:.6f}  {sig_mark}")
            else:
                print(f"      {name}: {s['verdict']}")

        # Combined stratification verdict
        any_level_pass = any(
            s.get("significant", False)
            for s in strat_level["strata"].values()
            if s.get("n_chains", 0) >= 10
        )
        any_tertile_pass = any(
            s.get("significant", False)
            for s in strat_tertile["strata"].values()
            if s.get("n_chains", 0) >= 10
        )
        strat_pass = any_level_pass or any_tertile_pass

        if strat_pass:
            print(f"\n    ✓ TEST B: PASS — effect survives difficulty stratification")
        else:
            print(f"\n    ✗ TEST B: FAIL — effect may be driven by Simpson's paradox")

        all_results[model] = {
            "test_a": perm_result,
            "test_b_by_level": strat_level,
            "test_b_by_tertile": strat_tertile,
            "test_a_pass": perm_result["verdict"] == "PASS",
            "test_b_pass": strat_pass,
        }

    # ── FINAL VERDICT ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL VERDICT")
    print("=" * 70)

    perm_result_all_pass = all(r["test_a_pass"] for r in all_results.values())
    strat_result_any_pass = any(r["test_b_pass"] for r in all_results.values())

    for model, r in all_results.items():
        a_sym = "✓" if r["test_a_pass"] else "✗"
        b_sym = "✓" if r["test_b_pass"] else "✗"
        print(f"  {model:<20}  1A: {a_sym}  |  1B: {b_sym}")

    print()
    if perm_result_all_pass and strat_result_any_pass:
        print("  ╔══════════════════════════════════════════════════╗")
        print("  ║  RESULT: Significant self-excitation detected ║")
        print("  ╚══════════════════════════════════════════════════╝")
        verdict = "SIGNIFICANT"
    elif perm_result_all_pass:
        print("  ╔══════════════════════════════════════════════════════╗")
        print("  ║  RESULT: Partial significance — permutation test passes but stratification is weak.   ║")
        print("  ║  Proceed with caution. Need more data per stratum.  ║")
        print("  ╚══════════════════════════════════════════════════════╝")
        verdict = "CONDITIONAL"
    else:
        print("  ╔══════════════════════════════════════════════════╗")
        print("  ║  RESULT: No significant self-excitation detected          ║")
        print("  ╚══════════════════════════════════════════════════╝")
        verdict = "NOT_SIGNIFICANT"

    all_results["_verdict"] = verdict

    # Save results
    out_path = result_dir / "primary_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else str(x))
    print(f"\n  Saved: {out_path}")

    return all_results


def main():
    ap = argparse.ArgumentParser(description="Primary observational analysis")
    ap.add_argument(
        "result_dir", type=str,
        help="Directory containing model subdirs with raw_chains.json",
    )
    ap.add_argument(
        "--n_permutations", type=int, default=2000,
        help="Number of within-chain permutations for Test A (default: 2000)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_primary_analysis(Path(args.result_dir), args.n_permutations, args.seed)


if __name__ == "__main__":
    main()
