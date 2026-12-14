# AGENTS.md

Replication of Lemma A.2 (back-runner's filtering problem, Appendix A.1 / Section 3.2) of *Back-running in the continuous-time
Kyle–Back model: equilibrium breakdown and recovery* (Deng, He, Luo, Wang) by Monte Carlo. Purely synthetic; no market data and no API keys.

## Layout
- `src/config.py` all parameters (module-level variables with meaning/unit/source); `src/filtering.py` K(t), gains, beta rules, (A.5) formula, Kalman replay;
  `src/simulation.py` Euler–Maruyama of the observation system with the (A.6) filter; `src/diagnostics.py` statistics; `src/reporting.py` summary/verdict flags and figures.
- `data/generate_synthetic.py` prior draws and Brownian increments (the only data code).
- `exp/exp1_filtering.py` the experiment; `tests/test_lemma_a2.py` the pytest suite; `results/` summary tables, figures, `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"` (there are no market-data tests)
- Experiment, full paper configuration (3 grid levels, 2 instances, about 25 min): `python -m exp.exp1_filtering`; smoke version: `python -m exp.exp1_filtering --quick`
- Everything: `bash reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; no `sys.path` edits; experiments are run from the repository root.
- Do not commit raw or date-indexed series, caches or `.html` files; `results/` holds aggregate tables and static figures only.
- API keys (if market data is ever added) live in an uncommitted `.env`.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
