"""Monte Carlo diagnostics for the claims of Lemma A.2 (posterior law, innovations (A.8), moment bound)."""

import numpy as np


def mean_with_se(x: np.ndarray) -> tuple[float, float]:
    """Sample mean and its Monte Carlo standard error."""
    n = x.size
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))


def posterior_moment_stats(err: np.ndarray, k_theory: float) -> dict[str, float]:
    """Moments of the filtering error V - m_t against the Gaussian law N(0, K(t)).

    Returns the mean, E[err^2]/K, E[err^4]/K^2 (3 under Gaussianity), skewness and excess kurtosis,
    each with its Monte Carlo standard error and the z-statistic against the value implied by Lemma A.2.
    """
    if k_theory <= 0:
        raise ValueError("k_theory must be positive")
    mean, mean_se = mean_with_se(err)
    mse, mse_se = mean_with_se(err**2)
    m4, m4_se = mean_with_se(err**4)
    mse_ratio, mse_ratio_se = mse / k_theory, mse_se / k_theory
    m4_ratio, m4_ratio_se = m4 / k_theory**2, m4_se / k_theory**2
    sd = np.sqrt(k_theory)
    skew, skew_se = mean_with_se((err / sd) ** 3)
    return {
        "err_mean": mean,
        "err_mean_se": mean_se,
        "z_err_mean": mean / mean_se,
        "mse": mse,
        "mse_over_K": mse_ratio,
        "mse_over_K_se": mse_ratio_se,
        "z_mse": (mse_ratio - 1.0) / mse_ratio_se,
        "m4_over_K2": m4_ratio,
        "m4_over_K2_se": m4_ratio_se,
        "z_m4": (m4_ratio - 3.0) / m4_ratio_se,
        "skewness": skew,
        "z_skewness": skew / skew_se,
    }


def ols_with_intercept(y: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on (1, x1, x2); returns the two slopes and their t-statistics."""
    x = np.column_stack([np.ones_like(y), x1, x2])
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    s2 = resid @ resid / (y.size - x.shape[1])
    se = np.sqrt(s2 * np.diag(xtx_inv))
    return beta[1:], beta[1:] / se[1:]


def innovation_stats(
    i_y: np.ndarray, i_r: np.ndarray, qv_y: np.ndarray, qv_r: np.ndarray, cv: np.ndarray, t: float
) -> dict[str, float]:
    """Brownian-motion checks of the residuals (A.8) at time t.

    I_t^Y, I_t^R have mean 0 and variance t; the sample quadratic variations average t and the
    sample cross-variation averages 0 (Levy characterisation used in the proof of Lemma A.2).
    """
    out: dict[str, float] = {}
    for name, i, qv in (("Y", i_y, qv_y), ("R", i_r, qv_r)):
        m, m_se = mean_with_se(i)
        out[f"I{name}_mean_z"] = m / m_se
        var_stat = i**2 / t
        v, v_se = mean_with_se(var_stat)
        out[f"I{name}_var_over_t"] = v
        out[f"I{name}_var_over_t_z"] = (v - 1.0) / v_se
        q, q_se = mean_with_se(qv / t)
        out[f"QV_{name}_over_t"] = q
        out[f"QV_{name}_over_t_z"] = (q - 1.0) / q_se
    c, c_se = mean_with_se(cv)
    out["CV_mean"] = c
    out["CV_mean_z"] = c / c_se
    out["IY_IR_corr"] = float(np.corrcoef(i_y, i_r)[0, 1])
    return out


def block_regression_stats(
    d_i_y: np.ndarray, d_i_r: np.ndarray, y_past: np.ndarray, r_past: np.ndarray
) -> dict[str, float]:
    """Regress the innovation increments of a block on the observed levels Y, R at the block start.

    Slopes are zero when the innovations are uncorrelated with the past observations.
    """
    out: dict[str, float] = {}
    for name, d in (("Y", d_i_y), ("R", d_i_r)):
        slopes, tstats = ols_with_intercept(d, y_past, r_past)
        out[f"reg_dI{name}_on_Y_slope"] = float(slopes[0])
        out[f"reg_dI{name}_on_Y_z"] = float(tstats[0])
        out[f"reg_dI{name}_on_R_slope"] = float(slopes[1])
        out[f"reg_dI{name}_on_R_z"] = float(tstats[1])
    return out


def second_moment_stats(m: np.ndarray, mu: float, prior_var: float, k_theory: float) -> dict[str, float]:
    """E[m_t^2] against the bound E[V^2] = mu^2 + Sigma_0 and the identity E[m^2] = E[V^2] - K(t)."""
    em2, em2_se = mean_with_se(m**2)
    bound = mu**2 + prior_var
    identity = bound - k_theory
    return {
        "Em2": em2,
        "Em2_se": em2_se,
        "Em2_bound": bound,
        "Em2_below_bound": float(em2 <= bound),
        "Em2_identity": identity,
        "z_Em2_identity": (em2 - identity) / em2_se,
    }
