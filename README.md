# P3 — Volatility Surface Dynamics & Forecasting

P3 is now a working free-data MVP for volatility-surface research. It calibrates raw SVI smiles on a bundled multi-date `SPY` options panel, aligns those smiles onto a fixed tenor by log-moneyness grid, extracts PCA surface factors, forecasts next-period factor moves with three baselines, and reports a variance-swap-style proxy signal.

The default run is intentionally offline and reproducible. `make run` uses the bundled fixture history in [`data/fixtures/spy_option_history.csv`](/Volumes/Crucial%20X9/projects/p3_vol_surface/data/fixtures/spy_option_history.csv). `make download` is separate and only caches the current free/public `SPY` snapshot from `yfinance`; it is useful for schema validation and future cache accumulation, but it is not equivalent to institutional SPX history.

## Current Status

- Environment: shared drive env at `/Volumes/Crucial X9/alpha_engine/.venv`
- Default mode: `fixture_history`
- Default outputs: [`results/default_fixture_mvp`](/Volumes/Crucial%20X9/projects/p3_vol_surface/results/default_fixture_mvp)
- Alpha trace: [`docs/alpha_engine_trace/blueprint.json`](/Volumes/Crucial%20X9/projects/p3_vol_surface/docs/alpha_engine_trace/blueprint.json) and [`docs/alpha_engine_trace/ambiguity_log.md`](/Volumes/Crucial%20X9/projects/p3_vol_surface/docs/alpha_engine_trace/ambiguity_log.md)

Measured default fixture run:

| Metric | Value |
| --- | ---: |
| Option rows | 5,760 |
| Surface dates | 80 |
| Calibrated smiles | 320 |
| Butterfly pass rate | 100.0% |
| Calendar pass rate | 100.0% |
| PCA EVR PC1 / PC2 / PC3 | 99.07% / 0.84% / 0.09% |
| Best surface model | `mlp` |
| Best model surface RMSE | `9.12e-05` |
| Best model factor directional accuracy | `0.500` |

Forecast metrics from [`forecast_metrics.csv`](/Volumes/Crucial%20X9/projects/p3_vol_surface/results/default_fixture_mvp/forecast_metrics.csv):

| Model | Factor RMSE | Directional Accuracy | Surface RMSE | Var-Swap Proxy Sharpe |
| --- | ---: | ---: | ---: | ---: |
| `mlp` | 4.0347 | 0.5000 | `9.12e-05` | 0.0000 |
| `ar1` | 4.1718 | `0.5278` | `9.39e-05` | `0.1321` |
| `har` | 5.1783 | 0.5185 | `1.1667e-04` | 0.0000 |

Interpretation: the MLP wins on surface reconstruction for the smooth bundled fixture, while the simpler AR(1) specification generates the strongest variance-proxy directional edge in this seeded setup.

## Commands

```bash
make install    # pip install -e .[dev] into /Volumes/Crucial X9/alpha_engine/.venv
make download   # cache current yfinance SPY option snapshot under /Volumes/Crucial X9/data/market_data/p3/
make run        # full offline fixture-backed pipeline
make test       # pytest with coverage on src/p3
```

The main config is [`configs/p3_config.yaml`](/Volumes/Crucial%20X9/projects/p3_vol_surface/configs/p3_config.yaml). Important keys:

- `data_mode`: `fixture_history`, `snapshot_cache`, or `synthetic`
- `paths.cache_dir`, `paths.results_dir`
- `market.underlier`
- `grid.tenors_days`, `grid.log_moneyness`
- `calibration.min_quotes_per_smile`, `calibration.bounds`, `calibration.optimizer`
- `forecast.horizon_days`, `forecast.lookback_days`, `forecast.n_pcs`
- `evaluation.var_swap_tenor_days`

## Wave 2 Extensions

- `garch.py`: Gaussian `GARCH(1,1)` maximum-likelihood fit plus next-step conditional-variance forecasting, with an EGARCH leverage baseline helper.
- `rbergomi.py`: rough Bergomi simulation, Monte Carlo pricing, variance-swap valuation, and single-smile calibration utilities.
- `realized_vol.py`: realized variance, bipower variation, jump diagnostics, and HAR-RV forecasting helpers for daily variance signals.
- `rough_vol_pipeline.py`: end-to-end Wave 2 comparison pipeline that lines up HAR-RV, GARCH(1,1), and rough Bergomi next-day variance forecasts.

## Week 8 Forecast Horserace

`src/p3/forecast_horserace.py` runs HAR-RV (Corsi 2009) and GARCH(1,1) (Bollerslev 1986) head-to-head on 1/5/22-day variance forecasts under MSE and QLIKE (Patton 2011) losses. Run `python scripts/run_forecast_horserace.py --spot-csv <path> --out-dir results/forecast_horserace/`.

Measured on 125 days of SPY spot (2025-10 → 2026-04, daily-RV proxy from squared log returns):

| Horizon | MSE winner | QLIKE winner | n |
| ---: | --- | --- | ---: |
| 1d  | GARCH | GARCH | 64 |
| 5d  | GARCH | HAR (very close) | 60 |
| 22d | GARCH | GARCH | 43 |

Honest caveat: n=126 is too small to invoke Diebold-Mariano confidently. The implied-vol PCA story (Wave 1 primary) unblocks at ~30 trading days of accrued option snapshots; the daily-snapshot scheduler is installed via macOS LaunchAgent at `~/Library/LaunchAgents/com.p3.daily-snapshot.plist` and fires weekdays 17:05 local. Calendar accrual starts 2026-04-20.

## Output Contract

Each run writes deterministic artifacts under `results/<run_name>/`:

- `cleaned_panel.csv`
- `calibration_table.csv`
- `no_arb_smile_checks.csv`
- `no_arb_calendar_checks.csv`
- `no_arb_summary.json`
- `surface_grid.csv`
- `pca_scores.csv`
- `pca_loadings.csv`
- `forecast_metrics.csv`
- `variance_swap_proxy.csv`
- `summary.json`
- `pca_explained_variance.png`
- `variance_swap_proxy.png`

## Data Notes

The repo uses one normalized option schema across fixture, synthetic, and live snapshot modes:

- `date`, `underlier`, `expiration`, `dte`, `option_type`, `strike`, `bid`, `ask`, `mid`, `implied_vol`, `spot`, `forward`, `log_moneyness`, `ttm`, `volume`, `open_interest`, `source`

In free-data mode the forward is proxied as `F = S * exp((r-q) * ttm)`, with config defaults `r=q=0`. That is acceptable for this MVP, but not for institutional SPX production research.

The current live snapshot smoke run succeeded on April 9, 2026 and wrote cache files under `/Volumes/Crucial X9/data/market_data/p3/spy/`. The retained quote count was sparse after cleaning, which is expected for a single free/public snapshot and is why the research default remains the bundled fixture history.

## Reproducibility

- Python: `3.14.3` (shared env at `/Volumes/Crucial X9/alpha_engine/.venv`)
- Seed: `seed: 42` in `configs/p3_config.yaml`
- Data: bundled fixture at `data/fixtures/spy_option_history.csv`; live snapshots accruing under `data/spy_snapshots/`
- Hardware: CPU-only; runs in <3 min on M2
- Entry points: `make run` (full pipeline), `make backtest` (alias of run), `make snapshot-today` (one-shot snapshot), `make test`
- Tests: `make test` — 55 passing, 2 skipped (MPS float64)

## Limits

- This is a `SPY` free-data MVP, not a substitute for SPX / WRDS / CBOE DataShop research.
- `snapshot_cache` mode only becomes useful for forecasting once multiple days of snapshots have been accumulated.
- The reported variance-swap path is a proxy signal based on forecast implied variance versus realized future variance. It is not a tradable production variance-swap backtest.
- The drive contract still says “Python 3.11 via uv,” while the shared env used here is Python 3.14.3. That mismatch is recorded as technical debt, not hidden.
