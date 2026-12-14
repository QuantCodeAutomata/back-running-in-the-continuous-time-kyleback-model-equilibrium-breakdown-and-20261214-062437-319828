"""Back-runner's filter of Lemma A.2: posterior variance, gains, exact posterior mean (A.5).

Public signatures
-----------------
coefficient_function(mean, amplitude, horizon) -> Callable[[ndarray], ndarray]
coefficient_grid(mean, amplitude, horizon, n_steps) -> ndarray            (left endpoints)
posterior_variance_closed_form(t, a, prior_var, chi) -> ndarray            (constant A)
posterior_variance_ode(times, a_func, prior_var, chi) -> ndarray           (K' = -chi A^2 K^2)
discrete_posterior_variance(a_grid, dt, prior_var, chi) -> ndarray         (n_steps + 1 values)
filter_gains(k_values, a_values, sigma, eps) -> (g, j)                     (eq. 3.3)
BetaRule = Callable[[step, Y, R, P, m], beta]
make_beta_rule(kind, gain, bound) -> BetaRule
"""

from typing import Callable

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.integrate import solve_ivp

BetaRule = Callable[[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def precision_of_signal(sigma: float, sigma_eps: float) -> tuple[float, float]:
    """Return (eps, chi) with eps = sigma_eps^-2 (Section 2.1) and chi = sigma^-2 + eps (eq. 3.2)."""
    if sigma <= 0 or sigma_eps <= 0:
        raise ValueError("sigma and sigma_eps must be positive")
    eps = sigma_eps**-2
    return eps, sigma**-2 + eps


def coefficient_function(mean: float, amplitude: float, horizon: float) -> Callable[[np.ndarray], np.ndarray]:
    """Continuous bounded coefficient c(t) = mean + amplitude*cos(2*pi*t/horizon)."""
    return lambda t: mean + amplitude * np.cos(2.0 * np.pi * np.asarray(t, dtype=float) / horizon)


def coefficient_grid(mean: float, amplitude: float, horizon: float, n_steps: int) -> np.ndarray:
    """Coefficient values at the left endpoints t_k = k*dt, k = 0..n_steps-1."""
    t = np.arange(n_steps) * (horizon / n_steps)
    return coefficient_function(mean, amplitude, horizon)(t)


def posterior_variance_closed_form(t: np.ndarray, a: float, prior_var: float, chi: float) -> np.ndarray:
    """K(t) = (Sigma_0^-1 + chi*A^2*t)^-1 for constant A (eq. 3.2)."""
    return 1.0 / (1.0 / prior_var + chi * a**2 * np.asarray(t, dtype=float))


def posterior_variance_ode(
    times: np.ndarray, a_func: Callable[[np.ndarray], np.ndarray], prior_var: float, chi: float
) -> np.ndarray:
    """Solve K'(t) = -chi*A(t)^2*K(t)^2, K(0) = Sigma_0 (eq. A.6) on the sorted grid `times`."""
    times = np.asarray(times, dtype=float)
    sol = solve_ivp(
        lambda t, k: -chi * a_func(t) ** 2 * k**2,
        (times[0], times[-1]),
        [prior_var],
        t_eval=times,
        rtol=1e-11,
        atol=1e-13,
    )
    if not sol.success:
        raise RuntimeError(f"K ODE integration failed: {sol.message}")
    return sol.y[0]


def discrete_posterior_variance(a_grid: np.ndarray, dt: float, prior_var: float, chi: float) -> np.ndarray:
    """Per-step precision update p <- p + chi*A(t_k)^2*dt of the discretised (A.5); returns K_0..K_n."""
    precision = 1.0 / prior_var + chi * np.concatenate(([0.0], np.cumsum(a_grid**2 * dt)))
    return 1.0 / precision


def filter_gains(k_values: np.ndarray, a_values: np.ndarray, sigma: float, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Filtering gains g = K*A/sigma^2 and j = eps*K*A (eq. 3.3)."""
    return k_values * a_values / sigma**2, eps * k_values * a_values


def make_beta_rule(kind: str, gain: float = 0.0, bound: float = np.inf) -> BetaRule:
    """Back-runner trading rate beta_t as a function of the state at the left endpoint of a step.

    kind: 'zero'            beta = 0
          'filter'          beta = gain*(m - P)
          'sin_y'           beta = gain*sin(Y)
          'clip_r_minus_y'  beta = clip(gain*(R - Y), -bound, bound)
    """
    if kind == "zero":
        return lambda step, y, r, p, m: np.zeros_like(y)
    if kind == "filter":
        return lambda step, y, r, p, m: gain * (m - p)
    if kind == "sin_y":
        return lambda step, y, r, p, m: gain * np.sin(y)
    if kind == "clip_r_minus_y":
        return lambda step, y, r, p, m: np.clip(gain * (r - y), -bound, bound)
    raise ValueError(f"unknown beta rule kind: {kind}")


def exact_posterior_mean(
    mu: float,
    prior_var: float,
    sigma: float,
    sigma_eps: float,
    dt: float,
    a_grid: np.ndarray,
    dy: np.ndarray,
    dr: np.ndarray,
    beta: np.ndarray,
    p_left: np.ndarray,
) -> np.ndarray:
    """Discretised eq. (A.5) along one or several paths (arrays of shape (..., n_steps)).

    m_n = K_n [mu/Sigma_0 + sum_k A_k/sigma^2 (dY_k - beta_k dt + A_k P_k dt)
                          + sum_k eps A_k (dR_k + A_k P_k dt)],  K_n^-1 = Sigma_0^-1 + chi sum_k A_k^2 dt.
    Returns the posterior mean after each step, shape (..., n_steps).
    """
    eps, chi = precision_of_signal(sigma, sigma_eps)
    k_after = discrete_posterior_variance(a_grid, dt, prior_var, chi)[1:]
    inc = (a_grid / sigma**2) * (dy - beta * dt + a_grid * p_left * dt) + eps * a_grid * (dr + a_grid * p_left * dt)
    return k_after * (mu / prior_var + np.cumsum(inc, axis=-1))


def kalman_replay(
    mu: float,
    prior_var: float,
    sigma: float,
    sigma_eps: float,
    dt: float,
    a_grid: np.ndarray,
    dy: np.ndarray,
    dr: np.ndarray,
    beta: np.ndarray,
    p_left: np.ndarray,
) -> np.ndarray:
    """Posterior mean of one path from a static-state Kalman filter (filterpy.kalman.KalmanFilter).

    State V with F = 1 and no process noise; step k observes the pair
    z_k = (dY_k - beta_k dt + A_k P_k dt, dR_k + A_k P_k dt) = A_k V dt + noise, H_k = (A_k dt, A_k dt)^T,
    R = diag(sigma^2 dt, sigma_eps^2 dt). Returns the mean after each step, shape (n_steps,).
    """
    kf = KalmanFilter(dim_x=1, dim_z=2)
    kf.x = np.array([[mu]])
    kf.P = np.array([[prior_var]])
    kf.F = np.eye(1)
    kf.Q = np.zeros((1, 1))
    kf.R = np.diag([sigma**2 * dt, sigma_eps**2 * dt])
    out = np.empty(a_grid.size)
    for k, a in enumerate(a_grid):
        z = np.array([[dy[k] - beta[k] * dt + a * p_left[k] * dt], [dr[k] + a * p_left[k] * dt]])
        kf.predict()
        kf.update(z, H=np.array([[a * dt], [a * dt]]))
        out[k] = kf.x[0, 0]
    return out
