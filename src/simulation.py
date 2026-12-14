"""Euler-Maruyama simulation of the coupled observation system (2.1) with the back-runner's filter (A.6).

Public signature
----------------
simulate_filtering(v, noise, rules, mu, prior_var, sigma, sigma_eps, dt, a_grid, lam_grid, k_exact,
                   test_steps, n_trace) -> dict with keys
    'rows'   : list of dicts, one per (rule, test step), with the diagnostics of src.diagnostics
    'lag_z'  : {rule: {statistic: z}} pooled lag-1 correlation z-statistics of the innovation increments
    'trace'  : {rule: {'dy','dr','beta','p_left','m'}} arrays (n_trace, n_steps) for the first paths
All rules see the same (V, dW^Y, dW^R) draws (common random numbers).
"""

from typing import Iterable, Iterator

import numpy as np

from src.diagnostics import (
    block_regression_stats,
    innovation_stats,
    posterior_moment_stats,
    second_moment_stats,
)
from src.filtering import BetaRule, discrete_posterior_variance, filter_gains, precision_of_signal


class _RuleState:
    """Per-rule path state, all arrays of length n_paths."""

    def __init__(self, n_paths: int, mu: float) -> None:
        z = np.zeros(n_paths)
        self.p = np.full(n_paths, mu)
        self.m = np.full(n_paths, mu)
        self.y, self.r = z.copy(), z.copy()
        self.s_a5 = z.copy()
        self.i_y, self.i_r = z.copy(), z.copy()
        self.qv_y, self.qv_r, self.cv = z.copy(), z.copy(), z.copy()
        self.prev_dy, self.prev_dr = z.copy(), z.copy()
        self.block: tuple[np.ndarray, ...] | None = None  # (Y, R, I^Y, I^R) at the previous test time
        self.lag_sums = {key: [0.0, 0.0] for key in ("IY_dY", "IY_dR", "IR_dY", "IR_dR")}


def simulate_filtering(
    v: np.ndarray,
    noise: Iterator[tuple[np.ndarray, np.ndarray]],
    rules: dict[str, BetaRule],
    mu: float,
    prior_var: float,
    sigma: float,
    sigma_eps: float,
    dt: float,
    a_grid: np.ndarray,
    lam_grid: np.ndarray,
    k_exact: np.ndarray,
    test_steps: Iterable[int],
    n_trace: int,
) -> dict:
    """Run all back-runner rules on common random numbers and collect the Lemma A.2 diagnostics."""
    n_steps, n_paths = a_grid.size, v.size
    if lam_grid.size != n_steps or k_exact.size != n_steps + 1:
        raise ValueError("a_grid, lam_grid and k_exact must have n_steps, n_steps and n_steps + 1 entries")
    eps, chi = precision_of_signal(sigma, sigma_eps)
    g_grid, j_grid = filter_gains(k_exact[:-1], a_grid, sigma, eps)
    k_a5 = discrete_posterior_variance(a_grid, dt, prior_var, chi)
    test_set = sorted(set(int(s) for s in test_steps))
    states = {name: _RuleState(n_paths, mu) for name in rules}
    n_trace = min(n_trace, n_paths)
    trace = {name: {key: np.zeros((n_trace, n_steps)) for key in ("dy", "dr", "beta", "p_left", "m")} for name in rules}
    rows: list[dict] = []
    ref_name = next(iter(rules))

    for step in range(1, n_steps + 1):
        dw_y, dw_r = next(noise)
        k = step - 1
        a, lam, g, j = a_grid[k], lam_grid[k], g_grid[k], j_grid[k]
        is_test = step in test_set
        ref_err = None
        for name, rule in rules.items():
            st = states[name]
            beta = rule(k, st.y, st.r, st.p, st.m)
            drift_alpha = a * (v - st.p)
            dy = (drift_alpha + beta) * dt + sigma * dw_y
            dr = drift_alpha * dt + sigma_eps * dw_r
            q = st.m - st.p
            inn_y = dy - (beta + a * q) * dt  # numerator of dI^Y in (A.8)
            inn_r = dr - a * q * dt  # numerator of dI^R in (A.8)
            tr = trace[name]
            tr["dy"][:, k], tr["dr"][:, k] = dy[:n_trace], dr[:n_trace]
            tr["beta"][:, k], tr["p_left"][:, k] = beta[:n_trace], st.p[:n_trace]
            st.s_a5 += (a / sigma**2) * (dy - beta * dt + a * st.p * dt) + eps * a * (dr + a * st.p * dt)
            d_i_y, d_i_r = inn_y / sigma, inn_r / sigma_eps
            if step > 1:
                for key, (y_inc, x_inc) in {
                    "IY_dY": (d_i_y, st.prev_dy),
                    "IY_dR": (d_i_y, st.prev_dr),
                    "IR_dY": (d_i_r, st.prev_dy),
                    "IR_dR": (d_i_r, st.prev_dr),
                }.items():
                    prod = y_inc * x_inc
                    st.lag_sums[key][0] += float(prod.sum())
                    st.lag_sums[key][1] += float((prod**2).sum())
            st.m = st.m + g * inn_y + j * inn_r
            tr["m"][:, k] = st.m[:n_trace]
            st.p = st.p + lam * dy
            st.y += dy
            st.r += dr
            st.i_y += d_i_y
            st.i_r += d_i_r
            st.qv_y += d_i_y**2
            st.qv_r += d_i_r**2
            st.cv += d_i_y * d_i_r
            st.prev_dy, st.prev_dr = dy, dr
            if is_test:
                err = v - st.m
                row = _test_row(name, step, step * dt, st, v, mu, prior_var, k_exact[step], k_a5[step])
                if name == ref_name:
                    ref_err = err
                    row["max_abs_err_diff_vs_ref"] = 0.0
                else:
                    row["max_abs_err_diff_vs_ref"] = float(np.abs(err - ref_err).max())
                if st.block is not None:
                    y0, r0, iy0, ir0 = st.block
                    row.update(block_regression_stats(st.i_y - iy0, st.i_r - ir0, y0, r0))
                st.block = (st.y.copy(), st.r.copy(), st.i_y.copy(), st.i_r.copy())
                rows.append(row)

    lag_z = {name: {key: s[0] / np.sqrt(s[1]) for key, s in states[name].lag_sums.items()} for name in rules}
    return {"rows": rows, "lag_z": lag_z, "trace": trace}


def _test_row(
    name: str, step: int, t: float, st: _RuleState, v: np.ndarray, mu: float, prior_var: float, k_t: float, k_a5_t: float
) -> dict:
    """Diagnostics of one rule at one test time."""
    row: dict = {"rule": name, "step": step, "t": t, "K_theory": k_t, "K_discrete": k_a5_t}
    row.update(posterior_moment_stats(v - st.m, k_t))
    row.update(second_moment_stats(st.m, mu, prior_var, k_t))
    row.update(innovation_stats(st.i_y, st.i_r, st.qv_y, st.qv_r, st.cv, t))
    m_a5 = k_a5_t * (mu / prior_var + st.s_a5)  # discretised (A.5)
    row["a5_max_abs_diff"] = float(np.abs(m_a5 - st.m).max())
    row["a5_rms_diff"] = float(np.sqrt(np.mean((m_a5 - st.m) ** 2)))
    row["a5_mse_over_K"] = float(np.mean((v - m_a5) ** 2) / k_t)
    return row
