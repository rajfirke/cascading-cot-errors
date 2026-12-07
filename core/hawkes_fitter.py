"""Discrete-time Hawkes process model for reasoning error cascades.

Three-tier analysis:
  Tier 1 — Non-parametric: P(error|prev error) vs P(error|prev correct)
  Tier 2 — AR(1): λ(t) = σ(μ + φ·e(t-1)), 2 params, no boundary issues
  Tier 3 — Full Hawkes: λ(t) = σ(μ + h(t)), h(t) = β·h(t-1) + α·e(t-1)

The AR(1) model is the Hawkes model with β=0. When β is poorly
identified (common with <100 errors), AR(1) gives stable estimates
while Hawkes hits boundary constraints.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid, logit
from scipy.stats import chi2, fisher_exact
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict


# ── result containers ────────────────────────────────────────────────

@dataclass
class HawkesResult:
    mu: float
    alpha: float
    beta: float
    log_likelihood: float
    aic: float
    bic: float
    branching_ratio: float
    n_observations: int
    n_chains: int
    n_params: int = 3
    converged: bool = True

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class PoissonResult:
    mu: float
    error_rate: float
    log_likelihood: float
    aic: float
    bic: float
    n_observations: int
    n_chains: int
    n_params: int = 1
    converged: bool = True

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class ModelComparison:
    hawkes: HawkesResult
    poisson: PoissonResult
    delta_aic: float          # positive ⇒ Hawkes preferred
    delta_bic: float
    lr_statistic: float       # likelihood-ratio test stat
    lr_p_value: float
    preferred_by_aic: str
    preferred_by_bic: str

    def to_dict(self) -> dict:
        return {
            "hawkes": self.hawkes.to_dict(),
            "poisson": self.poisson.to_dict(),
            "delta_aic": self.delta_aic,
            "delta_bic": self.delta_bic,
            "lr_statistic": self.lr_statistic,
            "lr_p_value": self.lr_p_value,
            "preferred_by_aic": self.preferred_by_aic,
            "preferred_by_bic": self.preferred_by_bic,
        }


# ── intensity computation ────────────────────────────────────────────

def compute_intensities(
    mu: float, alpha: float, beta: float, errors: np.ndarray
) -> np.ndarray:
    """Return λ(t) for every step using the recursive hidden state h."""
    T = len(errors)
    intensities = np.empty(T)
    h = 0.0
    for t in range(T):
        intensities[t] = sigmoid(mu + h)
        h = beta * h + alpha * errors[t]
    return intensities


# ── log-likelihood ───────────────────────────────────────────────────

_EPS = 1e-12


def hawkes_nll(params: np.ndarray, seqs: List[np.ndarray]) -> float:
    """Negative log-likelihood pooled across all chains."""
    mu, alpha, beta = params
    nll = 0.0
    for errors in seqs:
        lam = compute_intensities(mu, alpha, beta, errors)
        lam = np.clip(lam, _EPS, 1 - _EPS)
        nll -= np.sum(errors * np.log(lam) + (1 - errors) * np.log(1 - lam))
    return nll


# ── AR(1) log-likelihood ─────────────────────────────────────────────


def ar1_nll(params: np.ndarray, seqs: List[np.ndarray]) -> float:
    """Negative log-likelihood for Logistic-AR(1): λ(t) = σ(μ + φ·e(t-1))."""
    mu, phi = params
    nll = 0.0
    for errors in seqs:
        T = len(errors)
        if T < 2:
            continue
        p0 = np.clip(sigmoid(mu), _EPS, 1 - _EPS)
        nll -= errors[0] * np.log(p0) + (1 - errors[0]) * np.log(1 - p0)
        for t in range(1, T):
            p = np.clip(sigmoid(mu + phi * errors[t - 1]), _EPS, 1 - _EPS)
            nll -= errors[t] * np.log(p) + (1 - errors[t]) * np.log(1 - p)
    return nll


# ── MLE fitting ──────────────────────────────────────────────────────

def fit_hawkes(
    error_sequences: List[np.ndarray],
    n_restarts: int = 10,
    seed: int = 42,
) -> Optional[HawkesResult]:
    """Fit the Hawkes model via L-BFGS-B with multiple random restarts.

    Chains with fewer than 2 steps are dropped (no temporal structure).
    Returns *None* when fewer than 2 valid chains remain.
    """
    valid = [np.asarray(e, dtype=np.float64) for e in error_sequences if len(e) >= 2]
    if len(valid) < 2:
        return None

    n_obs = sum(len(e) for e in valid)
    total_errors = sum(e.sum() for e in valid)
    if total_errors < 10:
        return None

    mean_rate = np.clip(total_errors / n_obs, 0.01, 0.99)
    mu_init = logit(mean_rate)

    rng = np.random.RandomState(seed)
    bounds = [(-6.0, 6.0), (1e-6, 15.0), (1e-4, 1 - 1e-4)]

    best_res, best_nll = None, np.inf

    for _ in range(n_restarts):
        x0 = [
            mu_init + rng.normal(0, 0.5),
            rng.uniform(0.05, 3.0),
            rng.uniform(0.2, 0.9),
        ]
        try:
            res = minimize(
                hawkes_nll,
                x0,
                args=(valid,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            if res.fun < best_nll:
                best_nll = res.fun
                best_res = res
        except Exception:
            continue

    if best_res is None:
        return None

    mu, alpha, beta = best_res.x
    ll = -best_nll
    k = 3
    aic = 2 * k - 2 * ll
    bic = k * np.log(n_obs) - 2 * ll
    br = alpha / (1 - beta)

    return HawkesResult(
        mu=mu,
        alpha=alpha,
        beta=beta,
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        branching_ratio=br,
        n_observations=n_obs,
        n_chains=len(valid),
        converged=best_res.success,
    )


def fit_poisson(error_sequences: List[np.ndarray]) -> Optional[PoissonResult]:
    """Fit the constant-rate (Poisson) baseline (closed-form MLE)."""
    valid = [np.asarray(e, dtype=np.float64) for e in error_sequences if len(e) >= 1]
    if not valid:
        return None

    n_obs = sum(len(e) for e in valid)
    total_errors = sum(e.sum() for e in valid)
    p = np.clip(total_errors / n_obs, _EPS, 1 - _EPS)

    mu = logit(p)
    ll = total_errors * np.log(p) + (n_obs - total_errors) * np.log(1 - p)
    k = 1
    aic = 2 * k - 2 * ll
    bic = k * np.log(n_obs) - 2 * ll

    return PoissonResult(
        mu=mu,
        error_rate=float(p),
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        n_observations=n_obs,
        n_chains=len(valid),
    )


# ── model comparison ─────────────────────────────────────────────────

def compare_models(
    hawkes: HawkesResult, poisson: PoissonResult
) -> ModelComparison:
    """Compare via AIC, BIC, and nested likelihood-ratio test."""
    d_aic = poisson.aic - hawkes.aic
    d_bic = poisson.bic - hawkes.bic

    lr = max(-2 * (poisson.log_likelihood - hawkes.log_likelihood), 0.0)
    df = hawkes.n_params - poisson.n_params
    p_val = 1 - chi2.cdf(lr, df)

    return ModelComparison(
        hawkes=hawkes,
        poisson=poisson,
        delta_aic=d_aic,
        delta_bic=d_bic,
        lr_statistic=lr,
        lr_p_value=p_val,
        preferred_by_aic="hawkes" if d_aic > 0 else "poisson",
        preferred_by_bic="hawkes" if d_bic > 0 else "poisson",
    )


# ── Tier 2: Logistic AR(1) ──────────────────────────────────────

@dataclass
class AR1Result:
    mu: float
    phi: float
    log_likelihood: float
    aic: float
    bic: float
    n_observations: int
    n_chains: int
    n_params: int = 2
    converged: bool = True

    @property
    def p_error_baseline(self) -> float:
        return float(sigmoid(self.mu))

    @property
    def p_error_after_error(self) -> float:
        return float(sigmoid(self.mu + self.phi))

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["p_error_baseline"] = self.p_error_baseline
        d["p_error_after_error"] = self.p_error_after_error
        return d


def _ar1_nll(params: np.ndarray, seqs: List[np.ndarray]) -> float:
    mu, phi = params
    nll = 0.0
    for errors in seqs:
        for t in range(1, len(errors)):
            lam = sigmoid(mu + phi * errors[t - 1])
            lam = np.clip(lam, _EPS, 1 - _EPS)
            nll -= errors[t] * np.log(lam) + (1 - errors[t]) * np.log(1 - lam)
    return nll


def fit_ar1(
    error_sequences: List[np.ndarray],
    n_restarts: int = 10,
    seed: int = 42,
) -> Optional[AR1Result]:
    """Fit logistic AR(1): P(error_t) = sigma(mu + phi * error_{t-1})."""
    valid = [np.asarray(e, dtype=np.float64) for e in error_sequences if len(e) >= 2]
    if len(valid) < 2:
        return None

    n_obs = sum(len(e) - 1 for e in valid)
    total_errors = sum(e[1:].sum() for e in valid)
    if total_errors < 5:
        return None

    mean_rate = np.clip(total_errors / n_obs, 0.01, 0.99)
    mu_init = logit(mean_rate)

    rng = np.random.RandomState(seed)
    best_res, best_nll = None, np.inf

    for _ in range(n_restarts):
        x0 = [mu_init + rng.normal(0, 0.5), rng.uniform(0, 2)]
        try:
            res = minimize(
                _ar1_nll, x0, args=(valid,),
                method="L-BFGS-B",
                bounds=[(-6, 6), (0, 10)],
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            if res.fun < best_nll:
                best_nll, best_res = res.fun, res
        except Exception:
            continue

    if best_res is None:
        return None

    mu, phi = best_res.x
    ll = -best_nll
    k = 2
    aic = 2 * k - 2 * ll
    bic = k * np.log(n_obs) - 2 * ll

    return AR1Result(
        mu=mu, phi=phi,
        log_likelihood=ll, aic=aic, bic=bic,
        n_observations=n_obs, n_chains=len(valid),
        converged=best_res.success,
    )


def compare_ar1_vs_poisson(
    ar1: AR1Result, poisson: PoissonResult,
) -> Dict:
    """LR test: AR(1) vs Poisson (nested, df=1)."""
    lr = max(-2 * (poisson.log_likelihood - ar1.log_likelihood), 0.0)
    p_val = 1 - chi2.cdf(lr, 1)
    d_aic = poisson.aic - ar1.aic
    return {
        "delta_aic": d_aic,
        "lr_statistic": lr,
        "lr_p_value": p_val,
        "preferred": "ar1" if d_aic > 0 else "poisson",
    }


# ── bootstrap ────────────────────────────────────────────────────────

def bootstrap_branching_ratio(
    error_sequences: List[np.ndarray],
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
    max_ratio: float = 50.0,
) -> Tuple[float, float, List[float]]:
    """Bootstrap CI for the branching ratio (resamples whole chains).

    Fits with branching ratio above *max_ratio* are treated as degenerate
    (β ≈ 1) and excluded from the CI calculation.

    Returns ``(ci_lower, ci_upper, all_ratios)``.
    """
    rng = np.random.RandomState(seed)
    n = len(error_sequences)
    ratios: List[float] = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        resampled = [error_sequences[i] for i in idx]
        result = fit_hawkes(resampled, n_restarts=3, seed=rng.randint(0, 100_000))
        if result is not None and result.converged and result.branching_ratio < max_ratio:
            ratios.append(result.branching_ratio)

    if len(ratios) < max(10, n_bootstrap // 10):
        return (np.nan, np.nan, ratios)

    tail = (1 - confidence) / 2
    return (
        float(np.percentile(ratios, 100 * tail)),
        float(np.percentile(ratios, 100 * (1 - tail))),
        ratios,
    )


# ── simulation (mock mode) ──────────────────────────────────────────

def simulate_hawkes(
    mu: float,
    alpha: float,
    beta: float,
    n_chains: int,
    chain_lengths: Optional[List[int]] = None,
    seed: int = 42,
) -> List[np.ndarray]:
    """Draw error sequences from a discrete-time Hawkes process."""
    rng = np.random.RandomState(seed)
    if chain_lengths is None:
        chain_lengths = [rng.randint(5, 15) for _ in range(n_chains)]

    sequences: List[np.ndarray] = []
    for T in chain_lengths:
        errors = np.zeros(T)
        h = 0.0
        for t in range(T):
            lam = sigmoid(mu + h)
            errors[t] = rng.binomial(1, lam)
            h = beta * h + alpha * errors[t]
        sequences.append(errors)
    return sequences


# ── empirical conditional probabilities ──────────────────────────────

def empirical_conditional_probs(
    error_sequences: List[np.ndarray], max_lag: int = 10
) -> Dict[int, Tuple[float, int]]:
    """P(e_t=1 | e_{t-k}=1) for lag k = 1 … max_lag.

    Returns ``{lag: (probability, n_observations)}``.
    """
    results: Dict[int, Tuple[float, int]] = {}
    for k in range(1, max_lag + 1):
        given = error_count = 0
        for errors in error_sequences:
            T = len(errors)
            for t in range(k, T):
                if errors[t - k] == 1:
                    given += 1
                    error_count += int(errors[t])
        if given > 0:
            results[k] = (error_count / given, given)
    return results


def fitted_conditional_probs(
    mu: float, alpha: float, beta: float, max_lag: int = 10
) -> Dict[int, float]:
    """Model-predicted P(e_t=1 | single prior error at lag k)."""
    return {k: float(sigmoid(mu + alpha * beta ** k)) for k in range(1, max_lag + 1)}


# ── non-parametric tests ─────────────────────────────────────────────


def conditional_error_test(
    error_sequences: List[np.ndarray],
) -> Dict:
    """Compare P(error | prev_error) vs P(error | prev_correct).

    Uses one-sided Fisher's exact test (alternative: errors cluster).
    This is the simplest evidence of temporal
    dependence — no model assumptions needed.
    """
    from scipy.stats import fisher_exact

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

    table = [[e_after_err, a_err - e_after_err],
             [e_after_corr, a_corr - e_after_corr]]
    odds_ratio, fisher_p = fisher_exact(table, alternative="greater")

    return {
        "p_error_given_prev_error": float(p_ee),
        "p_error_given_prev_correct": float(p_ec),
        "ratio": float(p_ee / p_ec) if p_ec > 0 else float("inf"),
        "n_after_error": int(a_err),
        "n_after_correct": int(a_corr),
        "contingency_table": table,
        "odds_ratio": float(odds_ratio),
        "fisher_p_value": float(fisher_p),
    }


def lag_autocorrelation(
    error_sequences: List[np.ndarray], max_lag: int = 5,
) -> Dict[int, Dict]:
    """Autocorrelation of error indicators at lags 1..max_lag with p-values."""
    from scipy.stats import pearsonr

    results: Dict[int, Dict] = {}
    for lag in range(1, max_lag + 1):
        x_list, y_list = [], []
        for errors in error_sequences:
            for t in range(lag, len(errors)):
                x_list.append(errors[t - lag])
                y_list.append(errors[t])

        if len(x_list) < 20:
            continue

        x, y = np.array(x_list), np.array(y_list)
        if x.std() > 0 and y.std() > 0:
            corr, p_val = pearsonr(x, y)
        else:
            corr, p_val = 0.0, 1.0

        results[lag] = {
            "correlation": float(corr),
            "p_value": float(p_val),
            "n_pairs": len(x_list),
        }
    return results


# ── bootstrap for AR(1) φ ────────────────────────────────────────────


def bootstrap_phi(
    error_sequences: List[np.ndarray],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, List[float]]:
    """Bootstrap CI for the AR(1) excitation parameter φ.

    Resamples whole chains (preserves within-chain structure).
    Returns ``(ci_lower, ci_upper, all_phis)``.
    """
    rng = np.random.RandomState(seed)
    n = len(error_sequences)
    phis: List[float] = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        resampled = [error_sequences[i] for i in idx]
        result = fit_ar1(resampled, n_restarts=3, seed=rng.randint(0, 100_000))
        if result is not None and result.converged:
            phis.append(result.phi)

    if len(phis) < max(10, n_bootstrap // 10):
        return (np.nan, np.nan, phis)

    tail = (1 - confidence) / 2
    return (
        float(np.percentile(phis, 100 * tail)),
        float(np.percentile(phis, 100 * (1 - tail))),
        phis,
    )


# ── permutation test ─────────────────────────────────────────────────

def permutation_test(
    error_sequences: List[np.ndarray],
    n_permutations: int = 1000,
    seed: int = 42,
) -> Dict:
    """Test whether temporal ordering matters for the branching ratio.

    Randomly permutes error positions within each chain and re-fits Hawkes.
    If the observed branching ratio exceeds the 95th percentile of permuted
    ratios, the temporal structure is statistically significant.
    """
    observed = fit_hawkes(error_sequences, n_restarts=5, seed=seed)
    if observed is None:
        return {"observed_n": None, "p_value": None, "null_ratios": []}

    observed_n = observed.branching_ratio
    rng = np.random.RandomState(seed)
    null_ratios: List[float] = []

    for _ in range(n_permutations):
        permuted = [rng.permutation(e).astype(np.float64) for e in error_sequences]
        result = fit_hawkes(permuted, n_restarts=3, seed=rng.randint(0, 100_000))
        if result is not None and result.converged and result.branching_ratio < 50:
            null_ratios.append(result.branching_ratio)

    if len(null_ratios) < 50:
        return {"observed_n": observed_n, "p_value": None, "null_ratios": null_ratios}

    p_value = float(np.mean([r >= observed_n for r in null_ratios]))

    return {
        "observed_n": observed_n,
        "p_value": p_value,
        "null_mean": float(np.mean(null_ratios)),
        "null_95th": float(np.percentile(null_ratios, 95)),
        "n_permutations": len(null_ratios),
        "null_ratios": null_ratios,
    }
