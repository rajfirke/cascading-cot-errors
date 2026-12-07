"""Visualization and analysis for the Hawkes process pilot."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from core.hawkes_fitter import (
    HawkesResult,
    PoissonResult,
    ModelComparison,
    empirical_conditional_probs,
    fitted_conditional_probs,
)


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.facecolor": "white",
    }
)


# ── 1. Conditional error probability vs lag ──────────────────────────

def plot_conditional_error_probability(
    error_sequences: List[np.ndarray],
    hawkes: Optional[HawkesResult] = None,
    max_lag: int = 8,
    save_path: Optional[Path] = None,
) -> None:
    empirical = empirical_conditional_probs(error_sequences, max_lag)
    if not empirical:
        print("  [skip] Not enough data for conditional-probability plot.")
        return

    lags = sorted(empirical.keys())
    probs = [empirical[k][0] for k in lags]
    counts = [empirical[k][1] for k in lags]

    n_total = sum(len(e) for e in error_sequences)
    n_errors = sum(e.sum() for e in error_sequences)
    baseline = n_errors / n_total if n_total else 0

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(lags, probs, color="#4C72B0", alpha=0.7, zorder=2, label="Empirical")
    ax.axhline(baseline, ls="--", color="grey", lw=1.2, label=f"Baseline rate ({baseline:.3f})")

    for k, c in zip(lags, counts):
        ax.annotate(f"n={c}", (k, 0), fontsize=7, ha="center", va="bottom", color="0.4")

    if hawkes is not None:
        fitted = fitted_conditional_probs(hawkes.mu, hawkes.alpha, hawkes.beta, max_lag)
        fitted_vals = [fitted[k] for k in lags]
        ax.plot(lags, fitted_vals, "o-", color="#C44E52", ms=5, lw=1.5, label="Hawkes fit")

    ax.set_xlabel("Lag (steps)")
    ax.set_ylabel("P(error at t | error at t−k)")
    ax.set_title("Conditional Error Probability by Lag")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=9)
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ── 2. AIC / BIC comparison ─────────────────────────────────────────

def plot_aic_bic_comparison(
    comparison: ModelComparison,
    save_path: Optional[Path] = None,
) -> None:
    labels = ["AIC", "BIC"]
    hawkes_vals = [comparison.hawkes.aic, comparison.hawkes.bic]
    poisson_vals = [comparison.poisson.aic, comparison.poisson.bic]

    x = np.arange(len(labels))
    w = 0.32

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(x - w / 2, hawkes_vals, w, label="Hawkes", color="#4C72B0")
    ax.bar(x + w / 2, poisson_vals, w, label="Poisson", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Information Criterion")
    ax.set_title("Model Comparison: Hawkes vs Poisson")
    ax.legend()

    delta_text = (
        f"ΔAIC = {comparison.delta_aic:+.1f} | "
        f"ΔBIC = {comparison.delta_bic:+.1f}\n"
        f"LR p = {comparison.lr_p_value:.4f}"
    )
    ax.annotate(
        delta_text,
        xy=(0.98, 0.96),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="0.7"),
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ── 3. Bootstrap branching-ratio distribution ────────────────────────

def plot_branching_ratio_distribution(
    ratios: List[float],
    point_estimate: float,
    ci: Tuple[float, float],
    model_name: str = "",
    save_path: Optional[Path] = None,
) -> None:
    if len(ratios) < 10:
        print("  [skip] Too few bootstrap samples for distribution plot.")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(ratios, bins=min(40, len(ratios) // 5), color="#4C72B0", alpha=0.7, edgecolor="white")
    ax.axvline(point_estimate, color="#C44E52", ls="-", lw=2, label=f"Point est. = {point_estimate:.3f}")
    ax.axvline(ci[0], color="#C44E52", ls="--", lw=1, label=f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    ax.axvline(ci[1], color="#C44E52", ls="--", lw=1)
    ax.axvline(1.0, color="black", ls=":", lw=1.2, label="n = 1 (critical)")

    title = "Bootstrap Distribution of Branching Ratio"
    if model_name:
        title += f" ({model_name})"
    ax.set_title(title)
    ax.set_xlabel("Branching ratio n = α / (1−β)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ── 4. Fitted intensity overlay ──────────────────────────────────────

def plot_fitted_intensity(
    error_sequences: List[np.ndarray],
    hawkes: HawkesResult,
    n_examples: int = 4,
    save_path: Optional[Path] = None,
) -> None:
    from core.hawkes_fitter import compute_intensities

    seqs = [e for e in error_sequences if len(e) >= 4]
    if not seqs:
        print("  [skip] No chains long enough for intensity plot.")
        return

    n_examples = min(n_examples, len(seqs))
    fig, axes = plt.subplots(n_examples, 1, figsize=(8, 2.4 * n_examples), sharex=False)
    if n_examples == 1:
        axes = [axes]

    for ax, errors in zip(axes, seqs[:n_examples]):
        T = len(errors)
        ts = np.arange(T)
        lam = compute_intensities(hawkes.mu, hawkes.alpha, hawkes.beta, errors)

        ax.bar(ts, errors * 0.95, width=0.9, color="#C44E52", alpha=0.3, label="Errors")
        ax.plot(ts, lam, "o-", color="#4C72B0", ms=4, lw=1.5, label="λ(t) Hawkes")
        ax.axhline(
            1 / (1 + np.exp(-hawkes.mu)),
            ls="--",
            color="grey",
            lw=1,
            label=f"Baseline σ(μ)",
        )
        ax.set_ylabel("λ(t)")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("Step index t")
    axes[0].set_title("Fitted Hawkes Intensity vs Observed Errors")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ── 5. Branching ratio across models (multi-model) ──────────────────

def plot_branching_ratio_comparison(
    model_results: Dict[str, Tuple[float, Tuple[float, float]]],
    save_path: Optional[Path] = None,
) -> None:
    """Bar chart of branching ratio per model with CI whiskers.

    *model_results*: ``{model_name: (point_estimate, (ci_lo, ci_hi))}``.
    """
    if not model_results:
        return

    names = list(model_results.keys())
    points = [model_results[n][0] for n in names]
    ci_lo = [model_results[n][1][0] for n in names]
    ci_hi = [model_results[n][1][1] for n in names]
    err_lo = [p - lo for p, lo in zip(points, ci_lo)]
    err_hi = [hi - p for p, hi in zip(points, ci_hi)]

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 1.5), 4.5))
    x = np.arange(len(names))
    ax.bar(x, points, yerr=[err_lo, err_hi], capsize=5, color="#4C72B0", alpha=0.8)
    ax.axhline(1.0, ls=":", color="black", lw=1.2, label="n = 1 (critical)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Branching ratio n")
    ax.set_title("Branching Ratio by Model")
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ── 6. Error-rate heatmap across chain position ──────────────────────

def plot_error_rate_by_position(
    error_sequences: List[np.ndarray],
    n_bins: int = 10,
    save_path: Optional[Path] = None,
) -> None:
    """Error rate as a function of normalised chain position."""
    bins = {i: [] for i in range(n_bins)}
    for errors in error_sequences:
        T = len(errors)
        if T < 2:
            continue
        for t, e in enumerate(errors):
            b = min(int(t / T * n_bins), n_bins - 1)
            bins[b].append(e)

    positions = [(i + 0.5) / n_bins for i in range(n_bins)]
    rates = [np.mean(bins[i]) if bins[i] else 0 for i in range(n_bins)]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(positions, rates, width=0.8 / n_bins, color="#55A868", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Normalised position in chain")
    ax.set_ylabel("Error rate")
    ax.set_title("Error Rate by Chain Position")
    ax.set_xlim(0, 1)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ── JSON summary ─────────────────────────────────────────────────────

def save_summary(
    comparison: ModelComparison,
    branching_ci: Tuple[float, float],
    error_sequences: List[np.ndarray],
    model_name: str,
    save_path: Path,
    extra: Optional[Dict] = None,
) -> None:
    n_chains = len(error_sequences)
    total_steps = sum(len(e) for e in error_sequences)
    total_errors = sum(int(e.sum()) for e in error_sequences)
    mean_len = total_steps / n_chains if n_chains else 0

    summary = {
        "model": model_name,
        "n_chains": n_chains,
        "total_steps": total_steps,
        "total_errors": total_errors,
        "mean_chain_length": round(mean_len, 2),
        "mean_error_rate": round(total_errors / total_steps, 4) if total_steps else 0,
        "hawkes": comparison.hawkes.to_dict(),
        "poisson": comparison.poisson.to_dict(),
        "branching_ratio": {
            "point": round(comparison.hawkes.branching_ratio, 4),
            "ci_95_lower": round(branching_ci[0], 4) if not np.isnan(branching_ci[0]) else None,
            "ci_95_upper": round(branching_ci[1], 4) if not np.isnan(branching_ci[1]) else None,
        },
        "model_comparison": {
            "delta_aic": round(comparison.delta_aic, 2),
            "delta_bic": round(comparison.delta_bic, 2),
            "lr_statistic": round(comparison.lr_statistic, 4),
            "lr_p_value": round(comparison.lr_p_value, 6),
            "preferred_by_aic": comparison.preferred_by_aic,
            "preferred_by_bic": comparison.preferred_by_bic,
        },
    }
    if extra:
        summary.update(extra)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Saved: {save_path}")


# ── convenience: generate everything ─────────────────────────────────

def generate_all_plots(
    error_sequences: List[np.ndarray],
    comparison: ModelComparison,
    branching_ci: Tuple[float, float],
    bootstrap_ratios: List[float],
    model_name: str,
    output_dir: Path,
) -> None:
    """Generate and save all diagnostic plots + JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hawkes = comparison.hawkes

    print("\n[4/4] Generating analysis ...")

    plot_conditional_error_probability(
        error_sequences, hawkes, save_path=output_dir / "conditional_error_prob.png"
    )
    plot_aic_bic_comparison(comparison, save_path=output_dir / "aic_bic_comparison.png")
    plot_branching_ratio_distribution(
        bootstrap_ratios,
        hawkes.branching_ratio,
        branching_ci,
        model_name=model_name,
        save_path=output_dir / "branching_ratio_dist.png",
    )
    plot_fitted_intensity(
        error_sequences, hawkes, save_path=output_dir / "fitted_intensity.png"
    )
    plot_error_rate_by_position(
        error_sequences, save_path=output_dir / "error_rate_by_position.png"
    )
    save_summary(
        comparison, branching_ci, error_sequences, model_name,
        save_path=output_dir / "summary.json",
    )
