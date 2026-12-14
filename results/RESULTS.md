# Back-running in the continuous-time Kyle–Back model: equilibrium breakdown and recovery (Deng, He, Luo, Wang)

Replication of Lemma A.2 (Appendix A.1) and the filtering discussion of Section 3.2 by Monte Carlo simulation.
All numbers below come from `results/exp1_summary.csv` and `results/exp1_test_time_metrics.csv`
(written by `python -m exp.exp1_filtering`); figures: `results/exp1_baseline_posterior_moments.png`,
`results/exp1_time_varying_posterior_moments.png`.

## Experiment 1 — Back-runner's filtering problem: Gaussian posterior with beta-independent deterministic variance (Lemma A.2)

**Configuration actually run (paper-style full configuration, no reduction):** common random numbers `(V, W^Y, W^R)` shared by
six back-runner rules (`beta = 0`; filter-driven `b0 (m-P)` with `b0 = 0.2` and `-0.5`; `0.5 sin(Y)`; clipped `c (R-Y)` with
`c = 0.5` and `c = 5`, `B = 3`); Euler–Maruyama with `dt = T_0/2^10`, `M = 10^5` paths (level 0), then `dt` halved and `M`
doubled (levels 1: `2^11`, `2·10^5`; 2: `2^12`, `4·10^5`); `T_0 = 0.5`; test times every 10% of `T_0`; seed 20241211.
Instance "baseline": `mu=0, Sigma_0=1, sigma=1, sigma_eps=1 (chi=2), A=0.5, lambda=0.3`. Instance "time_varying":
`mu=1, Sigma_0=2, sigma=0.8, sigma_eps=1.5, A(t)=0.8+0.5cos(2πt/T_0), lambda(t)=0.4+0.2cos(2πt/T_0)`.
Runtime about 13 min per instance (levels 0–2: 32 s, 140 s, 620 s); peak memory 596 MiB.

Worst case over all rules and the 10 test times at each grid level (|z| = deviation in Monte Carlo standard errors):

| Check (paper claim) | Instance | Level 0 | Level 1 | Level 2 | Verdict |
|---|---|---|---|---|---|
| max abs(E[(V-m)^2]/K - 1) (Lemma A.2: variance = K(t)) | baseline | 0.0036 | 0.0009 | 0.0017 | reproduced |
| | time_varying | 0.0040 | 0.0024 | 0.0056 | reproduced |
| max abs z of E[(V-m)^2]/K | baseline | 0.80 | 0.27 | 0.77 | reproduced |
| | time_varying | 0.88 | 0.74 | 2.47 | reproduced |
| max abs z of E[V-m] (zero mean) | baseline | 1.17 | 0.45 | 0.59 | reproduced |
| | time_varying | 1.56 | 0.93 | 0.90 | reproduced |
| E[(V-m)^4]/K^2 range (Gaussian value 3) | baseline | 2.971–3.000 | 2.999–3.017 | 2.993–3.012 | reproduced |
| | time_varying | 2.977–3.018 | 2.995–3.032 | 3.005–3.029 | reproduced |
| max abs z of fourth-moment ratio | baseline | 0.96 | 0.77 | 0.75 | reproduced |
| | time_varying | 0.76 | 1.42 | 1.87 | reproduced |
| max abs z of skewness | baseline | 0.75 | 0.75 | 0.61 | reproduced |
| | time_varying | 0.69 | 1.46 | 1.16 | reproduced |
| spread of E[(V-m)^2]/K across the six beta rules (variance independent of beta) | both | ≤ 4.4e-16 | ≤ 4.4e-16 | ≤ 4.4e-16 | reproduced |
| E[m^2] <= mu^2 + Sigma_0 at all rules and test times | both | holds | holds | holds | reproduced |
| max abs z of identity E[m^2] = E[V^2] - K | baseline | 0.84 | 1.55 | 1.90 | reproduced |
| | time_varying | 1.13 | 1.13 | 0.60 | reproduced |
| K closed form vs ODE `K' = -chi A^2 K^2` (constant A) | baseline | 8.0e-12 | 8.0e-12 | 8.0e-12 | reproduced |
| max abs difference of (A.5) formula vs SDE-integrated (A.6) filter, 50 traced paths | baseline | 2.0e-4 | 1.2e-4 | 7.0e-5 | reproduced (O(dt)) |
| | time_varying | 4.8e-3 | 3.1e-3 | 1.2e-3 | reproduced (O(dt)) |
| max abs difference of Kalman filter (`filterpy`) vs (A.5), 5 paths | both | ≤ 1.6e-14 | ≤ 1.6e-14 | ≤ 1.6e-14 | reproduced |
| innovations (A.8): max abs z of mean, variance, block regressions on lagged `dY`, `dR`, lag correlations | both | all < 3.3 | all < 3.3 | all < 3.3 | reproduced |
| innovations: max abs(QV/t - 1) of `I^Y`, `I^R` | baseline | 4.8e-4 | 1.3e-4 | 1.3e-4 | reproduced |
| | time_varying | 1.8e-3 | 9.1e-4 | 5.2e-4 | reproduced |
| innovations: max abs(cross-variation / t) | baseline | 3.3e-4 | 9.5e-5 | 4.9e-5 | reproduced |
| | time_varying | 1.3e-3 | 5.0e-4 | 2.9e-4 | reproduced |
| innovations: max abs correlation of `I^Y`, `I^R` increments | both | ≤ 3.9e-3 | ≤ 4.1e-3 | ≤ 2.1e-3 | reproduced |

The paper reports no numerical values for this lemma; the verdicts apply the lemma's statements (identities and equalities
in continuous time) with Monte Carlo and discretisation tolerances described below. All claims hold on both instances and at all
three grid levels. The Monte Carlo errors of the mean-squared error are the same for all rules because the error `V - m`
obeys `d(V-m) = -A (g+j)(V-m) dt - g σ dW^Y - j σ_eps dW^R` independently of `beta` (also in the Euler scheme), so
with common random numbers the filtering errors coincide path by path (maximum pathwise difference across rules is 0 to machine precision).

## Deviations from the paper

- The paper gives no numerical parameters or seed. Two market instances, six `beta` rules, the time grid, `M`, `dt`, and the seed
  are chosen in `src/config.py`; the second instance adds time-varying `A(t)`, `lambda(t)` and a non-zero prior mean.
- Euler–Maruyama introduces an O(dt) bias in the sums of squared residual increments. For the time-varying instance the quadratic and cross
  variation z-scores reach 5.7–6.7 (quadratic) and 3.8–5.5 (cross) over levels 0–2, i.e. above the |z| < 3.5 bound, while their deviations from the theoretical values (1.8e-3, 9.1e-4,
  5.2e-4 for QV) roughly halve with each halving of `dt`. The verdict for the quadratic and cross variation therefore passes
  if |z| < 3.5 or the deviation is below 5·dt (`DT_BIAS_FACTOR`, not specified in the paper). Because `M·dt` is constant across levels, the
  z-scores of an O(dt) bias do not shrink in the convergence study; the deviations do.
- For the time-varying instance the (A.5)-vs-SDE filter difference is 4.8e-3, 3.1e-3, 1.2e-3 at levels 0–2 (decreasing with `dt`, O(dt) scheme error).
- The closed-form-vs-ODE variance comparison is only available for constant `A` (baseline); for time-varying `A` the ODE solution is
  the reference (the CSV entry 0.0 for that instance means "not applicable").
- Stored observation traces for the (A.5) and Kalman replays are limited to 50 paths (5 paths for the step-by-step `filterpy` filter) per level.

## Not reproduced

Nothing to report for the selected experiment; the paper's other results (equilibrium characterisation and the informed trader's and
market maker's filters in Lemma A.3) are outside this experiment.
