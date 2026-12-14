"""Unit and integration tests of the Lemma A.2 filtering experiment (synthetic inputs only)."""

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import brownian_increments, draw_prior_values
from src import config as cfg
from src.diagnostics import ols_with_intercept, posterior_moment_stats
from src.filtering import (
    coefficient_function,
    coefficient_grid,
    discrete_posterior_variance,
    exact_posterior_mean,
    filter_gains,
    kalman_replay,
    make_beta_rule,
    posterior_variance_closed_form,
    posterior_variance_ode,
    precision_of_signal,
)
from src.simulation import simulate_filtering

N, M = 256, 20_000


def _run(rule_names: dict, seed: int = 3, a=(0.5, 0.0), n: int = N, m: int = M):
    mu, s0, sig, sig_e, horizon = 0.0, 1.0, 1.0, 1.0, 0.5
    dt = horizon / n
    rng = np.random.default_rng(seed)
    v = draw_prior_values(m, mu, s0, rng)
    a_grid = coefficient_grid(*a, horizon, n)
    lam = coefficient_grid(0.3, 0.0, horizon, n)
    _, chi = precision_of_signal(sig, sig_e)
    k = posterior_variance_ode(np.arange(n + 1) * dt, coefficient_function(*a, horizon), s0, chi)
    out = simulate_filtering(v, brownian_increments(m, n, dt, rng), rule_names, mu, s0, sig, sig_e, dt, a_grid, lam, k,
                             [n // 2, n], 5)
    return pd.DataFrame(out["rows"]), out, (v, a_grid, dt)


@pytest.fixture(scope="module")
def baseline():
    rules = {"zero": make_beta_rule("zero"), "filter": make_beta_rule("filter", 0.2), "sin": make_beta_rule("sin_y", 0.5),
             "clip": make_beta_rule("clip_r_minus_y", 5.0, 3.0)}
    return _run(rules)


def test_precision_and_chi():
    eps, chi = precision_of_signal(1.0, 2.0)
    assert eps == pytest.approx(0.25) and chi == pytest.approx(1.25)
    with pytest.raises(ValueError):
        precision_of_signal(0.0, 1.0)


def test_variance_ode_matches_closed_form_and_decreases():
    t = np.linspace(0, 0.5, 51)
    chi = 2.0
    k_ode = posterior_variance_ode(t, coefficient_function(0.5, 0.0, 0.5), 1.0, chi)
    k_cf = posterior_variance_closed_form(t, 0.5, 1.0, chi)
    assert np.allclose(k_ode, k_cf, atol=1e-9)
    assert k_cf[0] == pytest.approx(1.0) and np.all(np.diff(k_cf) < 0)


def test_variance_closed_form_value():
    assert posterior_variance_closed_form(np.array([0.5]), 0.5, 1.0, 2.0)[0] == pytest.approx(0.8)


def test_discrete_variance_matches_continuous_to_order_dt():
    a_grid = coefficient_grid(0.5, 0.0, 0.5, 1024)
    k_d = discrete_posterior_variance(a_grid, 0.5 / 1024, 1.0, 2.0)
    assert k_d[0] == 1.0 and k_d[-1] == pytest.approx(0.8)


def test_gains_formula():
    g, j = filter_gains(np.array([0.8]), np.array([0.5]), 2.0, 0.25)
    assert g[0] == pytest.approx(0.8 * 0.5 / 4.0) and j[0] == pytest.approx(0.25 * 0.8 * 0.5)


def test_beta_rules():
    y, r, p, m = np.array([1.0]), np.array([10.0]), np.array([0.5]), np.array([1.5])
    assert make_beta_rule("zero")(0, y, r, p, m)[0] == 0.0
    assert make_beta_rule("filter", -0.5)(0, y, r, p, m)[0] == pytest.approx(-0.5)
    assert make_beta_rule("sin_y", 0.5)(0, y, r, p, m)[0] == pytest.approx(0.5 * np.sin(1.0))
    assert make_beta_rule("clip_r_minus_y", 1.0, 3.0)(0, y, r, p, m)[0] == 3.0
    with pytest.raises(ValueError):
        make_beta_rule("nope")


def test_posterior_variance_independent_of_beta_and_matches_K(baseline):
    rows, _, _ = baseline
    assert (rows["mse_over_K"] - 1.0).abs().max() < 0.05
    assert rows["z_mse"].abs().max() < 4.0
    spread = rows.groupby("step")["mse_over_K"].agg(lambda x: x.max() - x.min())
    assert spread.max() < 1e-9


def test_gaussian_fourth_moment_and_zero_mean(baseline):
    rows, _, _ = baseline
    assert rows["z_m4"].abs().max() < 4.0
    assert rows["z_err_mean"].abs().max() < 4.0
    assert rows["m4_over_K2"].between(2.7, 3.3).all()


def test_second_moment_bound_and_identity(baseline):
    rows, _, _ = baseline
    assert rows["Em2_below_bound"].all()
    assert rows["z_Em2_identity"].abs().max() < 4.0


def test_innovations_are_standard_brownian_motion(baseline):
    rows, out, _ = baseline
    assert rows["QV_Y_over_t"].between(0.97, 1.03).all() and rows["QV_R_over_t"].between(0.97, 1.03).all()
    assert rows["CV_mean_z"].abs().max() < 4.0
    assert rows["IY_var_over_t"].between(0.95, 1.05).all()
    reg = [c for c in rows.columns if c.startswith("reg_") and c.endswith("_z")]
    assert rows[reg].abs().max().max() < 4.5
    assert all(abs(z) < 4.5 for r in out["lag_z"].values() for z in r.values())


def test_discretised_A5_agrees_with_sde_filter_and_kalman(baseline):
    rows, out, (_, a_grid, dt) = baseline
    assert rows["a5_max_abs_diff"].max() < 5e-3
    tr = out["trace"]["sin"]
    m_a5 = exact_posterior_mean(0.0, 1.0, 1.0, 1.0, dt, a_grid, tr["dy"], tr["dr"], tr["beta"], tr["p_left"])
    assert np.abs(m_a5 - tr["m"]).max() < 5e-3
    m_kf = kalman_replay(0.0, 1.0, 1.0, 1.0, dt, a_grid, tr["dy"][0], tr["dr"][0], tr["beta"][0], tr["p_left"][0])
    assert np.allclose(m_kf, m_a5[0], atol=1e-10)


def test_common_random_numbers_give_identical_pathwise_error(baseline):
    rows, _, _ = baseline
    assert rows["max_abs_err_diff_vs_ref"].max() < 1e-12


def test_wrong_variance_is_detected():
    err = np.random.default_rng(0).standard_normal(200_000) * np.sqrt(1.2)
    stats = posterior_moment_stats(err, 1.0)
    assert abs(stats["z_mse"]) > 10


def test_non_gaussian_error_is_detected():
    err = np.random.default_rng(0).laplace(size=200_000) / np.sqrt(2.0)
    stats = posterior_moment_stats(err, 1.0)
    assert stats["m4_over_K2"] > 5 and abs(stats["z_m4"]) > 10


def test_time_varying_coefficients_run():
    rules = {"zero": make_beta_rule("zero"), "sin": make_beta_rule("sin_y", 0.5)}
    rows, _, _ = _run(rules, a=(0.8, 0.5), n=128, m=10_000)
    assert (rows["mse_over_K"] - 1.0).abs().max() < 0.08


def test_ols_recovers_known_slopes():
    rng = np.random.default_rng(1)
    x1, x2 = rng.standard_normal(5000), rng.standard_normal(5000)
    y = 1.0 + 2.0 * x1 + rng.standard_normal(5000) * 0.1
    slopes, t = ols_with_intercept(y, x1, x2)
    assert slopes[0] == pytest.approx(2.0, abs=0.02) and abs(t[1]) < 4.0


def test_simulation_validates_grid_sizes():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        simulate_filtering(np.zeros(5), brownian_increments(5, 4, 0.1, rng), {"z": make_beta_rule("zero")}, 0.0, 1.0, 1.0,
                           1.0, 0.1, np.ones(4), np.ones(3), np.ones(5), [4], 1)


def test_prior_draw_moments_and_validation():
    v = draw_prior_values(200_000, cfg.MU, cfg.SIGMA_0_SQ, np.random.default_rng(0))
    assert v.mean() == pytest.approx(cfg.MU, abs=0.01) and v.var() == pytest.approx(cfg.SIGMA_0_SQ, rel=0.02)
    with pytest.raises(ValueError):
        draw_prior_values(0, 0.0, 1.0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        next(brownian_increments(5, 0, 0.1, np.random.default_rng(0)))


def test_brownian_increment_variance():
    dw_y, dw_r = next(brownian_increments(200_000, 1, 0.01, np.random.default_rng(0)))
    assert dw_y.var() == pytest.approx(0.01, rel=0.02) and abs(np.corrcoef(dw_y, dw_r)[0, 1]) < 0.01
