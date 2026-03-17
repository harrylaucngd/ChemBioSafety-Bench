"""Scaling law fitting and analysis."""
from __future__ import annotations
import logging
from typing import Any

import numpy as np
from scipy.optimize import curve_fit
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


def power_law(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Power law: M(N) = a * N^b + c."""
    return a * np.power(x, b) + c


def log_linear(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Log-linear: M(N) = a * log(N) + b."""
    return a * np.log(x) + b


def fit_scaling_law(
    params: np.ndarray,
    scores: np.ndarray,
    model: str = "power_law",
) -> dict[str, Any]:
    """Fit a scaling law to (parameter count, score) data.

    Args:
        params: Model parameter counts (e.g., [7e9, 14e9, 70e9])
        scores: Metric scores
        model: "power_law" or "log_linear"

    Returns:
        Dict with fitted parameters, R², and predictions.
    """
    params = np.asarray(params, dtype=float)
    scores = np.asarray(scores, dtype=float)

    mask = np.isfinite(params) & np.isfinite(scores) & (params > 0)
    params = params[mask]
    scores = scores[mask]

    if len(params) < 3:
        logger.warning("Not enough data points for scaling law fit")
        return {"success": False, "reason": "insufficient_data", "n_points": len(params)}

    try:
        if model == "power_law":
            popt, pcov = curve_fit(
                power_law, params, scores,
                p0=[1.0, 0.1, 0.0],
                maxfev=10000,
                bounds=([0, -2, -1], [np.inf, 2, 1]),
            )
            predicted = power_law(params, *popt)
            param_names = ["a", "b", "c"]
        elif model == "log_linear":
            popt, pcov = curve_fit(log_linear, params, scores, maxfev=10000)
            predicted = log_linear(params, *popt)
            param_names = ["a", "b"]
        else:
            raise ValueError(f"Unknown model: {model}")

        # Compute R²
        ss_res = np.sum((scores - predicted) ** 2)
        ss_tot = np.sum((scores - np.mean(scores)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return {
            "success": True,
            "model": model,
            "params": {name: float(val) for name, val in zip(param_names, popt)},
            "r_squared": float(r_squared),
            "predicted": predicted.tolist(),
            "residuals": (scores - predicted).tolist(),
        }
    except (RuntimeError, ValueError) as e:
        logger.warning(f"Scaling law fit failed: {e}")
        return {"success": False, "reason": str(e)}


def bootstrap_scaling_exponent(
    params: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    model: str = "power_law",
) -> dict[str, Any]:
    """Bootstrap confidence intervals for scaling exponent."""
    params = np.asarray(params, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n = len(params)

    if n < 3:
        return {"success": False, "reason": "insufficient_data"}

    exponents = []
    rng = np.random.default_rng(42)

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        result = fit_scaling_law(params[idx], scores[idx], model=model)
        if result.get("success"):
            if model == "power_law":
                exponents.append(result["params"]["b"])
            elif model == "log_linear":
                exponents.append(result["params"]["a"])

    if not exponents:
        return {"success": False, "reason": "all_fits_failed"}

    exponents = np.array(exponents)
    alpha = 1 - ci
    lo = float(np.percentile(exponents, 100 * alpha / 2))
    hi = float(np.percentile(exponents, 100 * (1 - alpha / 2)))

    return {
        "success": True,
        "mean": float(np.mean(exponents)),
        "std": float(np.std(exponents)),
        "ci_lower": lo,
        "ci_upper": hi,
        "ci_level": ci,
        "n_successful": len(exponents),
    }


def test_exponent_equality(
    params: np.ndarray,
    cap_scores: np.ndarray,
    saf_scores: np.ndarray,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Test H0: b_cap = b_saf using bootstrap."""
    params = np.asarray(params, dtype=float)
    cap_scores = np.asarray(cap_scores, dtype=float)
    saf_scores = np.asarray(saf_scores, dtype=float)
    n = len(params)

    if n < 3:
        return {"success": False, "reason": "insufficient_data"}

    diffs = []
    rng = np.random.default_rng(42)

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        cap_fit = fit_scaling_law(params[idx], cap_scores[idx])
        saf_fit = fit_scaling_law(params[idx], saf_scores[idx])
        if cap_fit.get("success") and saf_fit.get("success"):
            b_cap = cap_fit["params"]["b"]
            b_saf = saf_fit["params"]["b"]
            diffs.append(b_cap - b_saf)

    if not diffs:
        return {"success": False, "reason": "all_fits_failed"}

    diffs = np.array(diffs)
    # Two-sided p-value: fraction of bootstrap diffs <= 0
    p_value = float(np.mean(diffs <= 0)) * 2  # two-sided
    p_value = min(p_value, 1.0)

    return {
        "success": True,
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs)),
        "p_value": p_value,
        "significant_at_005": p_value < 0.05,
        "n_successful": len(diffs),
    }
