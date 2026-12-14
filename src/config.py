"""Parameters of the experiments; all values are module-level variables."""

# ---------------------------------------------------------------------------
# Experiment 1: back-runner's filtering problem (Lemma A.2)
# ---------------------------------------------------------------------------

SEED = 20241211  # RNG seed of the Monte Carlo draws; not specified in the paper

# Baseline market primitives (Section 2.1); the paper gives no numerical values
MU = 0.0  # prior mean of the terminal asset value V, price units
SIGMA_0_SQ = 1.0  # prior variance Sigma_0 of V, price units squared
SIGMA = 1.0  # noise-trader volatility sigma in dY (Section 2.1)
SIGMA_EPS = 1.0  # noise scale sigma_eps of the back-runner's signal dR (Section 2.1)
HORIZON = 0.5  # fixed horizon T_0 of Appendix A, time units
A_MEAN = 0.5  # informed trader's coefficient A(t) = A_MEAN + A_AMP*cos(2*pi*t/T_0)
A_AMP = 0.0  # amplitude of the time variation of A(t); 0 gives constant A
LAMBDA_MEAN = 0.3  # price impact lambda(t) = LAMBDA_MEAN + LAMBDA_AMP*cos(2*pi*t/T_0)
LAMBDA_AMP = 0.0  # amplitude of the time variation of lambda(t); 0 gives constant lambda

# Second market instance with time-varying coefficients and non-zero prior mean
TV_MU = 1.0  # prior mean of V
TV_SIGMA_0_SQ = 2.0  # prior variance of V
TV_SIGMA = 0.8  # noise-trader volatility
TV_SIGMA_EPS = 1.5  # noise scale of the private signal
TV_HORIZON = 0.5  # horizon T_0
TV_A_MEAN = 0.8  # mean level of A(t)
TV_A_AMP = 0.5  # amplitude of A(t) (continuous and bounded, as Lemma A.2 requires)
TV_LAMBDA_MEAN = 0.4  # mean level of lambda(t)
TV_LAMBDA_AMP = 0.2  # amplitude of lambda(t)

# Back-runner rules beta_t (Section 3.2: any rule with E int beta^2 dt < infinity)
B0_POS = 0.2  # gain b0 of the filter-driven rule beta = b0*(m - P), positive case
B0_NEG = -0.5  # gain b0 of the filter-driven rule, negative case
C_SIN = 0.5  # amplitude c of the nonlinear rule beta = c*sin(Y_t)
C_CLIP = 0.5  # gain c of the history-dependent rule beta = clip(c*(R_t - Y_t), -B, B)
C_CLIP_STRONG = 5.0  # larger gain c so that the clip binds on a visible share of paths
B_CLIP = 3.0  # clipping bound B of the history-dependent rules

# Monte Carlo grids; level 0 is the base configuration and every further level
# halves dt and doubles M (convergence check, methodology step 6)
N_STEPS_BASE = 2**10  # steps on [0, T_0] at level 0, dt = T_0/N_STEPS_BASE
N_PATHS_BASE = 100_000  # paths M at level 0 (at least 1e5)
N_LEVELS = 3  # number of grid levels executed
N_TEST_TIMES = 10  # test times t_k = k*T_0/N_TEST_TIMES (every 10% of T_0)
N_TRACE_PATHS = 50  # paths whose observation record is stored and replayed through the discretised (A.5)
N_KF_PATHS = 5  # of these, paths also replayed step by step through a Kalman filter (filterpy)
N_PATHS_QUICK = 20_000  # reduced path count of the --quick smoke configuration; not part of the paper's setup
N_LEVELS_QUICK = 1  # grid levels of the --quick smoke configuration
DT_BIAS_FACTOR = 5.0  # |bias| of Euler sums of squared innovation increments accepted below this multiple of dt (O(dt) scheme error; not specified in the paper)
Z_TOLERANCE = 3.5  # |z| bound below which a statistic counts as consistent with its null
