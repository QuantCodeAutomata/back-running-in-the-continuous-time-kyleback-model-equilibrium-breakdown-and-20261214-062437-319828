# Back-running in the continuous-time Kyle–Back model: equilibrium breakdown and recovery

Paper: *Back-running in the continuous-time Kyle–Back model: equilibrium breakdown and recovery*
(Deng, He, Luo, Wang). This repository replicates the paper's first stochastic filtering result,
Lemma A.2 (Appendix A.1; Section 3.2), by Monte Carlo simulation.

## Experiment 1 — Back-runner's filtering problem: Gaussian posterior with beta-independent deterministic variance (Lemma A.2)

Setting: the informed trader uses `alpha_t = A(t)(V - P_t)`, the price is `P_t = mu + int_0^t lambda dY`, and the
back-runner observes `dY = (alpha + beta) dt + sigma dW^Y`, `dR = alpha dt + sigma_eps dW^R`. For several back-runner rules
`beta` (zero, filter-driven `b0 (m - P)`, nonlinear `c sin(Y)`, history-dependent clipped `c (R - Y)`) the experiment checks:

1. the posterior of `V` given `(Y, R)` is Gaussian with deterministic variance `K(t) = (Sigma_0^{-1} + chi int_0^t A^2)^{-1}`,
   `chi = sigma^{-2} + eps`, `eps = sigma_eps^{-2}`, identical for every `beta` (`E[(V-m)^2] = K`, `E[(V-m)^4] = 3 K^2`);
2. the posterior mean follows the Kalman–Bucy-type dynamics (A.6) with gains `g = K A / sigma^2`, `j = eps K A`; it agrees
   with the discretised exact formula (A.5) and with a step-by-step Kalman filter (`filterpy`);
3. the normalised residuals (A.8) behave as a standard 2D Brownian motion (quadratic variation `t`, zero cross-variation,
   no correlation with past increments of `Y`, `R`);
4. `E[m_t^2] <= E[V^2] = mu^2 + Sigma_0` (Section 3.2), and `K' = -chi A^2 K^2` (closed form vs ODE).

Two market instances are simulated (constant coefficients; time-varying `A(t)`, `lambda(t)` with non-zero prior mean),
with common random numbers across rules, three grid levels (`dt = T_0/2^10` with `M = 10^5` paths, then `dt` halved and `M`
doubled twice). The paper gives no numerical parameter values or seed; all choices are in `src/config.py`.

## Layout

- `src/` — `config.py` (parameters), `filtering.py` (K, gains, beta rules, (A.5), Kalman replay), `simulation.py`
  (Euler–Maruyama of the observation system with the (A.6) filter), `diagnostics.py`, `reporting.py`
- `data/generate_synthetic.py` — synthetic draws of `V` and Brownian increments (no market data is used)
- `exp/exp1_filtering.py` — the experiment
- `tests/` — pytest suite
- `results/` — summary tables, figures, `RESULTS.md`

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.exp1_filtering            # paper configuration (about 25 minutes, < 1 GiB RAM)
python -m exp.exp1_filtering --quick    # reduced smoke configuration (M = 20000, one level)
bash reproduce.sh                       # tests + experiment
```
