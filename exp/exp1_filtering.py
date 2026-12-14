"""Experiment 1: back-runner's filtering problem (Lemma A.2) verified by Monte Carlo.

Run from the repository root:  python -m exp.exp1_filtering [--quick]
"""

import argparse
import resource
import time

import numpy as np
import pandas as pd

from data.generate_synthetic import brownian_increments, draw_prior_values
from src import config as cfg
from src.filtering import (
    coefficient_function,
    coefficient_grid,
    exact_posterior_mean,
    kalman_replay,
    make_beta_rule,
    posterior_variance_closed_form,
    posterior_variance_ode,
    precision_of_signal,
)
from src.reporting import plot_variance_and_kurtosis, summarize_level
from src.simulation import simulate_filtering

RESULTS = "results"

INSTANCES = {
    "baseline": dict(
        mu=cfg.MU, prior_var=cfg.SIGMA_0_SQ, sigma=cfg.SIGMA, sigma_eps=cfg.SIGMA_EPS, horizon=cfg.HORIZON,
        a=(cfg.A_MEAN, cfg.A_AMP), lam=(cfg.LAMBDA_MEAN, cfg.LAMBDA_AMP),
    ),
    "time_varying": dict(
        mu=cfg.TV_MU, prior_var=cfg.TV_SIGMA_0_SQ, sigma=cfg.TV_SIGMA, sigma_eps=cfg.TV_SIGMA_EPS, horizon=cfg.TV_HORIZON,
        a=(cfg.TV_A_MEAN, cfg.TV_A_AMP), lam=(cfg.TV_LAMBDA_MEAN, cfg.TV_LAMBDA_AMP),
    ),
}


def build_rules() -> dict:
    """The back-runner rules of Section 3.2 tested in the experiment."""
    return {
        "beta=0": make_beta_rule("zero"),
        f"filter b0={cfg.B0_POS}": make_beta_rule("filter", cfg.B0_POS),
        f"filter b0={cfg.B0_NEG}": make_beta_rule("filter", cfg.B0_NEG),
        f"c*sin(Y), c={cfg.C_SIN}": make_beta_rule("sin_y", cfg.C_SIN),
        f"clip(c(R-Y)), c={cfg.C_CLIP}": make_beta_rule("clip_r_minus_y", cfg.C_CLIP, cfg.B_CLIP),
        f"clip(c(R-Y)), c={cfg.C_CLIP_STRONG}": make_beta_rule("clip_r_minus_y", cfg.C_CLIP_STRONG, cfg.B_CLIP),
    }


def variance_curve(p: dict, t: np.ndarray, chi: float) -> tuple[np.ndarray, float]:
    """K(t) on t; closed form for constant A, ODE otherwise. Also returns the closed-form vs ODE gap."""
    a_func = coefficient_function(*p["a"], p["horizon"])
    k_ode = posterior_variance_ode(t, a_func, p["prior_var"], chi)
    if p["a"][1] == 0.0:
        k = posterior_variance_closed_form(t, p["a"][0], p["prior_var"], chi)
        return k, float(np.abs(k - k_ode).max())
    return k_ode, 0.0


def kalman_checks(out: dict, p: dict, dt: float, a_grid: np.ndarray) -> dict:
    """Replay the stored observation records through (A.5) and a Kalman filter."""
    a5_vs_sde, kf_vs_a5 = 0.0, 0.0
    for tr in out["trace"].values():
        m_a5 = exact_posterior_mean(p["mu"], p["prior_var"], p["sigma"], p["sigma_eps"], dt, a_grid,
                                    tr["dy"], tr["dr"], tr["beta"], tr["p_left"])
        a5_vs_sde = max(a5_vs_sde, float(np.abs(m_a5 - tr["m"]).max()))
        for i in range(cfg.N_KF_PATHS):
            m_kf = kalman_replay(p["mu"], p["prior_var"], p["sigma"], p["sigma_eps"], dt, a_grid,
                                 tr["dy"][i], tr["dr"][i], tr["beta"][i], tr["p_left"][i])
            kf_vs_a5 = max(kf_vs_a5, float(np.abs(m_kf - m_a5[i]).max()))
    return {"a5_vs_sde": a5_vs_sde, "kf_vs_a5": kf_vs_a5}


def run_level(name: str, level: int, n_paths: int, n_steps: int, seed: int) -> tuple[pd.DataFrame, dict, dict]:
    """Simulate one instance on grid level `level`; return test-time rows, summary and the K curve."""
    p = INSTANCES[name]
    dt = p["horizon"] / n_steps
    rng = np.random.default_rng(seed)
    v = draw_prior_values(n_paths, p["mu"], p["prior_var"], rng)
    a_grid = coefficient_grid(*p["a"], p["horizon"], n_steps)
    lam_grid = coefficient_grid(*p["lam"], p["horizon"], n_steps)
    _, chi = precision_of_signal(p["sigma"], p["sigma_eps"])
    k_exact, ode_gap = variance_curve(p, np.arange(n_steps + 1) * dt, chi)
    test_steps = [int(round(k * n_steps / cfg.N_TEST_TIMES)) for k in range(1, cfg.N_TEST_TIMES + 1)]
    out = simulate_filtering(v, brownian_increments(n_paths, n_steps, dt, rng), build_rules(), p["mu"], p["prior_var"],
                             p["sigma"], p["sigma_eps"], dt, a_grid, lam_grid, k_exact, test_steps, cfg.N_TRACE_PATHS)
    rows = pd.DataFrame(out["rows"])
    summary = summarize_level(rows, out["lag_z"], kalman_checks(out, p, dt, a_grid), cfg.Z_TOLERANCE, dt, cfg.DT_BIAS_FACTOR)
    summary["max_abs_K_closed_form_minus_ode"] = ode_gap
    rows.insert(0, "level", level)
    rows.insert(0, "instance", name)
    return rows, summary, {"t": np.arange(n_steps + 1) * dt, "k": k_exact}


def main(quick: bool) -> None:
    n_levels = cfg.N_LEVELS_QUICK if quick else cfg.N_LEVELS
    base_paths = cfg.N_PATHS_QUICK if quick else cfg.N_PATHS_BASE
    all_rows, summaries = [], []
    for name in INSTANCES:
        for level in range(n_levels):
            n_paths, n_steps = base_paths * 2**level, cfg.N_STEPS_BASE * 2**level
            start = time.time()
            rows, summary, curve = run_level(name, level, n_paths, n_steps, cfg.SEED + level)
            elapsed = time.time() - start
            summary = {"instance": name, "level": level, "n_paths": n_paths, "n_steps": n_steps,
                       "dt": INSTANCES[name]["horizon"] / n_steps, "seconds": elapsed, **summary}
            print(f"{name} level {level}: M={n_paths} n={n_steps} {elapsed:.0f}s "
                  f"mse/K max dev {summary['max_abs_dev_mse_over_K']:.4f} "
                  f"i={summary['claim_i_variance_and_gaussian']} beta-indep={summary['claim_i_beta_independent']} "
                  f"iii={summary['claim_iii_innovations_BM']} bound={summary['second_moment_bound']}", flush=True)
            all_rows.append(rows)
            summaries.append(summary)
            if level == n_levels - 1:
                plot_variance_and_kurtosis(
                    rows, (curve["t"], curve["k"]),
                    f"Lemma A.2: {name} instance, M={n_paths}, dt=T0/{n_steps}",
                    f"{RESULTS}/exp1_{name}_posterior_moments.png")
    pd.concat(all_rows, ignore_index=True).to_csv(f"{RESULTS}/exp1_test_time_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(f"{RESULTS}/exp1_summary.csv", index=False)
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smoke configuration (fewer paths, one grid level)")
    main(parser.parse_args().quick)
