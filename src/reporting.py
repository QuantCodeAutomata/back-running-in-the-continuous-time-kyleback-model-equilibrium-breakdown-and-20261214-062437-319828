"""Aggregation of Lemma A.2 diagnostics into summary tables, verdicts and static figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LAG_KEYS = ("IY_dY", "IY_dR", "IR_dY", "IR_dR")


def summarize_level(rows: pd.DataFrame, lag_z: dict, kalman: dict, z_tol: float, dt: float, dt_bias_factor: float) -> dict:
    """One summary line for a (instance, level) block of test-time rows.

    Columns: worst |z| of every Lemma A.2 check over rules and test times, rule spread of the filtering
    error, the discrete (A.5) vs SDE-filter agreement, and a pass flag for each of claims (i)-(iii).
    The Euler-Maruyama sums of squared innovation increments carry an O(dt) bias that is not a sampling error, so
    quadratic and cross variation (relative to t) pass if |z| < z_tol or the deviation is below dt_bias_factor * dt.
    """
    spread = rows.groupby("step")["mse_over_K"].agg(lambda x: x.max() - x.min()).max()
    reg_z = [c for c in rows.columns if c.startswith("reg_") and c.endswith("_z")]
    out = {
        "max_abs_z_mse_over_K": rows["z_mse"].abs().max(),
        "max_abs_dev_mse_over_K": (rows["mse_over_K"] - 1.0).abs().max(),
        "max_rule_spread_mse_over_K": spread,
        "max_pathwise_err_diff_across_rules": rows["max_abs_err_diff_vs_ref"].max(),
        "max_abs_z_err_mean": rows["z_err_mean"].abs().max(),
        "max_abs_z_m4_over_K2": rows["z_m4"].abs().max(),
        "m4_over_K2_min": rows["m4_over_K2"].min(),
        "m4_over_K2_max": rows["m4_over_K2"].max(),
        "max_abs_z_skewness": rows["z_skewness"].abs().max(),
        "Em2_bound_holds_all": bool(rows["Em2_below_bound"].all()),
        "max_abs_z_Em2_identity": rows["z_Em2_identity"].abs().max(),
        "max_abs_z_IY_IR_mean": max(rows["IY_mean_z"].abs().max(), rows["IR_mean_z"].abs().max()),
        "max_abs_z_innovation_var": max(rows["IY_var_over_t_z"].abs().max(), rows["IR_var_over_t_z"].abs().max()),
        "max_abs_z_quadratic_variation": max(rows["QV_Y_over_t_z"].abs().max(), rows["QV_R_over_t_z"].abs().max()),
        "max_abs_z_cross_variation": rows["CV_mean_z"].abs().max(),
        "max_abs_dev_quadratic_variation": max(
            (rows["QV_Y_over_t"] - 1.0).abs().max(), (rows["QV_R_over_t"] - 1.0).abs().max()
        ),
        "max_abs_dev_cross_variation_over_t": (rows["CV_mean"] / rows["t"]).abs().max(),
        "max_abs_corr_IY_IR": rows["IY_IR_corr"].abs().max(),
        "max_abs_z_block_regression": rows[reg_z].abs().max().max() if reg_z else np.nan,
        "max_abs_z_lag_correlation": max(abs(v) for r in lag_z.values() for v in r.values()),
        "max_abs_diff_A5_vs_SDE_filter": rows["a5_max_abs_diff"].max(),
        "max_abs_diff_A5_trace_vs_SDE_filter": kalman["a5_vs_sde"],
        "max_abs_diff_kalman_vs_A5": kalman["kf_vs_a5"],
    }
    out["claim_i_variance_and_gaussian"] = bool(
        out["max_abs_z_mse_over_K"] < z_tol and out["max_abs_z_err_mean"] < z_tol and out["max_abs_z_m4_over_K2"] < z_tol
    )
    out["claim_i_beta_independent"] = bool(out["max_rule_spread_mse_over_K"] < 1e-6)
    bias_tol = dt_bias_factor * dt
    qv_ok = out["max_abs_z_quadratic_variation"] < z_tol or out["max_abs_dev_quadratic_variation"] < bias_tol
    cv_ok = out["max_abs_z_cross_variation"] < z_tol or out["max_abs_dev_cross_variation_over_t"] < bias_tol
    out["claim_iii_innovations_BM"] = bool(
        qv_ok
        and cv_ok
        and max(
            out["max_abs_z_IY_IR_mean"],
            out["max_abs_z_innovation_var"],
            out["max_abs_z_block_regression"],
            out["max_abs_z_lag_correlation"],
        )
        < z_tol
    )
    out["second_moment_bound"] = out["Em2_bound_holds_all"]
    return out


def plot_variance_and_kurtosis(rows: pd.DataFrame, k_curve: tuple[np.ndarray, np.ndarray], title: str, path: str) -> None:
    """Static figure: MC E[(V-m)^2] vs K(t) per rule, and E[(V-m)^4]/K^2 vs 3."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t_grid, k_grid = k_curve
    ax[0].plot(t_grid, k_grid, "k-", label="K(t) (theory)")
    for name, grp in rows.groupby("rule", sort=False):
        ax[0].plot(grp["t"], grp["mse"], "o--", ms=4, label=name)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("E[(V - m_t)^2]")
    ax[0].set_title("Posterior variance")
    ax[0].legend(fontsize=7)
    for name, grp in rows.groupby("rule", sort=False):
        ax[1].errorbar(grp["t"], grp["m4_over_K2"], yerr=2 * grp["m4_over_K2_se"], fmt="o", ms=3, label=name)
    ax[1].axhline(3.0, color="k", ls="-", label="Gaussian value 3")
    ax[1].set_xlabel("t")
    ax[1].set_ylabel("E[(V - m_t)^4] / K(t)^2")
    ax[1].set_title("Fourth-moment ratio (±2 s.e.)")
    ax[1].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
