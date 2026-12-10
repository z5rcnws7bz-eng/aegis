"""Scenario-level statistical uncertainty and hypothesis testing helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def paired_bootstrap_ci(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261208,
) -> dict[str, float]:
    """Compute paired scenario-level bootstrap CI for mean(values_a - values_b)."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("values_a and values_b must be non-empty arrays of equal length")

    diffs = a - b
    observed_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean_diff": observed_diff,
        "ci_low": lo,
        "ci_high": hi,
        "std_err": float(np.std(boot_means, ddof=1)),
    }


def paired_permutation_test(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    n_permutations: int = 5000,
    seed: int = 20261208,
) -> dict[str, float]:
    """Monte Carlo two-sided paired sign-flip permutation test at the scenario level.

    Uses ``n_permutations`` random sign flips with the Phipson-Smyth ``+1`` estimator
    (not exhaustive exact enumeration unless ``2**n <= n_permutations``).
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("values_a and values_b must be non-empty arrays of equal length")

    diffs = a - b
    obs = abs(float(np.mean(diffs)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(diffs)))
    perm_means = np.abs((signs * diffs).mean(axis=1))
    p_value = float((np.sum(perm_means >= (obs - 1e-12)) + 1) / (n_permutations + 1))
    return {"abs_mean_diff": obs, "p_value": p_value}


def mcnemar_paired_binary(
    correct_a: list[int] | np.ndarray,
    correct_b: list[int] | np.ndarray,
) -> dict[str, float]:
    """Exact binomial McNemar test for paired scenario-level binary outcomes."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("correct_a and correct_b must have equal non-zero length")

    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    discordant = n10 + n01
    if discordant == 0:
        return {"n_a_only": n10, "n_b_only": n01, "p_value": 1.0}

    binom_res = stats.binomtest(
        k=min(n10, n01), n=discordant, p=0.5, alternative="two-sided"
    )
    p_val = float(binom_res.pvalue)
    return {"n_a_only": n10, "n_b_only": n01, "p_value": p_val}


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def two_way_factorial_effects(
    outcomes: list[float] | np.ndarray,
    factor_grounding: list[int] | np.ndarray,
    factor_abstention: list[int] | np.ndarray,
    cluster_ids: list[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate main effects and interaction via OLS contrast coding (0/1 factors).

    When ``cluster_ids`` (e.g. independent scenario IDs in repeated-measures
    2x2 evaluation) are provided, uses cluster-robust covariance at the scenario
    level; otherwise falls back to HC3 heteroskedasticity-robust SEs.
    """
    import statsmodels.api as sm

    y = np.asarray(outcomes, dtype=float)
    g = np.asarray(factor_grounding, dtype=float)
    ab = np.asarray(factor_abstention, dtype=float)
    design = np.column_stack([np.ones_like(y), g, ab, g * ab])
    ols = sm.OLS(y, design)
    if cluster_ids is not None:
        groups = np.asarray(cluster_ids)
        n_clusters = len(np.unique(groups))
        if n_clusters < 2 or len(y) <= 4:
            ols_plain = ols.fit()
            return {
                "cov_type": "insufficient_clusters_for_se",
                "intercept": float(ols_plain.params[0]),
                "grounding_main_effect": float(ols_plain.params[1]),
                "grounding_p_value": None,
                "abstention_main_effect": float(ols_plain.params[2]),
                "abstention_p_value": None,
                "interaction_effect": float(ols_plain.params[3]),
                "interaction_p_value": None,
                "r_squared": float(ols_plain.rsquared),
            }
        model = ols.fit(cov_type="cluster", cov_kwds={"groups": groups})
        cov_label = "cluster_scenario"
    else:
        model = ols.fit(cov_type="HC3")
        cov_label = "HC3_unclustered"
    return {
        "cov_type": cov_label,
        "intercept": float(model.params[0]),
        "grounding_main_effect": float(model.params[1]),
        "grounding_p_value": float(model.pvalues[1]),
        "abstention_main_effect": float(model.params[2]),
        "abstention_p_value": float(model.pvalues[2]),
        "interaction_effect": float(model.params[3]),
        "interaction_p_value": float(model.pvalues[3]),
        "r_squared": float(model.rsquared),
    }
