# P3 — Volatility Surface Dynamics (SVI · SSVI · rBergomi · HAR-RV vs GARCH)

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/) [![Tests](https://img.shields.io/badge/tests-55%20passing%2C%202%20skipped-brightgreen.svg)](tests/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![Data](https://img.shields.io/badge/data-SPY%20fixtures%20%2B%20daily%20accrual-informational.svg)](#daily-spy-snapshot-accrual)

> A free-data SPY volatility research repo that fits smiles, compresses surface moves into PCA factors, and keeps the forecasting claims honest.

## TL;DR

- The default fixture is almost a pure level-factor story: PC1 explains `99.07%` of aligned surface variance.
- The no-arbitrage SSVI fixture is broader but still concentrated: PC1 is `89.14%`, PC2 is `10.60%`.
- HAR-RV and GARCH(1,1) are close on the stored 125-day realized-variance benchmark, with GARCH winning `h=1` and `h=22` and `h=5` effectively split.
- The repo is built to keep accruing daily SPY option-chain snapshots after the close so the implied-vol panel can grow beyond the bundled fixtures.

![PCA explained variance — SSVI fixture](results/fixture_ssvi/pca_explained_variance.png)

## Background

P3 is about a narrow question with a broad modeling stack: how should a small, reproducible research repo represent and forecast volatility-surface dynamics without over-claiming what a short free-data sample can support?

The implied-vol side starts with smile parametrization. A raw option chain is not yet a stable time-series object, because expiries rotate, listed strikes drift with spot, and the shape of the smile is easiest to compare in log-moneyness space rather than in raw strikes. P3 therefore calibrates daily slices in total variance, evaluates those slices on a fixed tenor-by-log-moneyness grid, and runs PCA on the aligned surface representation instead of on unstable parameter vectors.

The realized-vol side is intentionally simpler. While the surface history is still accruing, the repo can already run a walk-forward benchmark on SPY daily spot history using an annualized squared-return variance proxy. That gives a defensible HAR-RV versus GARCH(1,1) horserace now, rather than waiting for months of additional option snapshots before saying anything quantitative.

The stored artifacts already cover the core story:

- `5,760` option rows in each fixture run.
- `80` surface dates in the stored fixture history.
- `320` calibrated smiles in each fixture run.
- `100%` butterfly and calendar pass rates in the stored fixture summaries.
- Best default-fixture surface RMSE of `9.12e-05`.
- A real snapshot integration path that already verifies live SPY chain ingestion, even though it does not yet have enough dates for a fair time-series PCA exercise.

## Methods

### SVI

P3 fits raw SVI to total variance slice by slice:

```text
w(k) = a + b * [rho * (k - m) + sqrt((k - m)^2 + sigma^2)]
```

where `k` is log-moneyness and `w(k)` is total variance. This is the Gatheral parameterization: compact, interpretable, and still flexible enough to recover the left-skewed SPY-style smile that shows up in the fixture panels.

The stored fixture outputs write the calibrated parameters into `results/*/calibration_table.csv`, which is why the README can show a saved smile with market crosses against a fitted SVI curve instead of using a hand-drawn schematic.

### SSVI

SVI handles one slice at a time. SSVI is the repo's way to put surface structure around those smiles and keep the no-arbitrage discussion explicit. In practice that matters because the interesting object for PCA is not a single smile but the daily movement of an aligned surface across tenors and log-moneyness buckets.

The bundled SSVI fixture is useful because it changes the factor mix. The default fixture looks almost one-dimensional, while the SSVI fixture still has a dominant level factor but leaves visibly more room for a second mode.

### rBergomi

The rough-vol component is intentionally prototype-grade. It sits in the repo as the structural bridge between smile geometry and variance forecasting, not as a polished institutional calibration engine. That is the right level of ambition here: show the modeling link, keep the implementation readable, and stay honest about how much inference a short realized-vol history can support.

### HAR-RV

HAR-RV follows Corsi (2009). The forecasting regression uses daily, weekly, and monthly realized-variance averages as predictors for the future average realized variance over the target horizon. In this repo, that means a transparent linear benchmark whose signal source is easy to inspect and explain.

### GARCH(1,1)

GARCH(1,1) follows Bollerslev (1986). Returns feed the conditional-variance recursion, and the fitted variance is iterated forward analytically over each forecast horizon. That gives the repo a canonical parametric benchmark with enough structure to matter and little enough complexity to keep the comparison legible.

### Evaluation

The stored realized-vol horserace uses:

- `125` trading days from October 10, 2025 through April 10, 2026.
- `initial_window=60`.
- Forecast horizons `(1, 5, 22)`.
- Two losses: MSE and QLIKE.

QLIKE is reported because the target is a noisy realized-variance proxy rather than latent variance:

```text
QLIKE(actual, forecast) = log(forecast) + actual / forecast - 1
```

That matters. MSE is easy to read, but QLIKE is the more defensible ranking metric when the realized-vol target is itself imperfect.

## Headline figures

### Example SVI smile fit

The README renderer looks for a saved implied-vol slice under `results/` before using any synthetic fallback. In the current repo it pulls a clean fixture slice from `results/default_fixture_mvp/cleaned_panel.csv`, deduplicates call and put quotes at the same strike, and overlays the saved SVI parameters from `results/default_fixture_mvp/calibration_table.csv`.

![SVI smile fit](results/readme_figures/svi_smile_fit.png)

### PCA of implied-vol surface

The fixture comparison is the simplest way to see what the repo is really extracting. The default fixture is almost all level. The SSVI fixture is still dominated by the first component, but it is less degenerate.

![PCA explained variance — default fixture](results/default_fixture_mvp/pca_explained_variance.png)
![PCA explained variance — SSVI fixture](results/fixture_ssvi/pca_explained_variance.png)

### Variance-swap proxy term structure

These plots matter because they connect the smile-fitting layer to a more directly variance-linked object. The point is not that the repo has solved variance-swap modeling; the point is that the fitted surface is already being turned into something economically interpretable.

![Variance swap proxy — default fixture](results/default_fixture_mvp/variance_swap_proxy.png)
![Variance swap proxy — SSVI fixture](results/fixture_ssvi/variance_swap_proxy.png)

### HAR-RV vs GARCH(1,1) horserace

The stored benchmark summary in `results/forecast_horserace/summary.json` is:

- `h=1`: HAR MSE `1.6230e-03`, QLIKE `-3.5361`; GARCH MSE `1.5487e-03`, QLIKE `-3.5690`.
- `h=5`: HAR MSE `3.4571e-04`, QLIKE `-3.5546`; GARCH MSE `3.2469e-04`, QLIKE `-3.5503`.
- `h=22`: HAR MSE `1.4910e-04`, QLIKE `-3.6378`; GARCH MSE `1.2348e-04`, QLIKE `-3.6856`.

The existing repo chart shows the aggregate comparison. The README-specific figure makes the horizon split explicit.

![QLIKE and MSE losses](results/forecast_horserace/qlike_mse.png)
![HAR vs GARCH losses by horizon](results/readme_figures/har_vs_garch_losses.png)

The ranking is the important part:

- GARCH wins cleanly at `h=1`.
- `h=5` is close enough that the answer depends on which loss you emphasize.
- GARCH wins again at `h=22`.

## What's in the repo

The codebase is small enough to navigate directly and modular enough to map onto the research narrative:

- `src/p3/svi_calibration.py` fits raw SVI smiles on total variance.
- `src/p3/ssvi.py` calibrates and evaluates no-arbitrage SSVI surfaces.
- `src/p3/surface_pca.py` aligns surfaces on a fixed grid and computes PCA factors.
- `src/p3/rbergomi.py` and `src/p3/rough_vol_pipeline.py` cover the rough-vol prototype.
- `src/p3/forecast_horserace.py` runs the HAR-RV versus GARCH(1,1) walk-forward benchmark.
- `src/p3/daily_snapshot.py` and `scripts/daily_spy_snapshot.py` handle incremental SPY snapshot accrual.
- `results/default_fixture_mvp/`, `results/fixture_ssvi/`, `results/forecast_horserace/`, and `results/real_snapshot_mvp/` contain the cached outputs referenced throughout this README.
- `scripts/render_readme_figures.py` regenerates the two README-specific figures.

Quick tree:

```text
p3_vol_surface/
|-- configs/
|-- data/
|-- docs/
|-- results/
|   |-- default_fixture_mvp/
|   |-- fixture_ssvi/
|   |-- forecast_horserace/
|   |-- readme_figures/
|   \-- real_snapshot_mvp/
|-- scripts/
|-- src/
|   \-- p3/
|-- tests/
|-- memo.md
|-- Makefile
|-- pyproject.toml
\-- README.md
```

## How to reproduce

```bash
git clone https://github.com/pdwi2020/p3_vol_surface.git
cd p3_vol_surface
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e .
make backtest
make test   # 55 passing + 2 skipped (MPS float64)
```

Useful follow-ups:

- `make download` fetches the current SPY snapshot path used by the loader.
- `make snapshot-today` runs the standalone daily snapshot command once.
- `python scripts/run_forecast_horserace.py` regenerates the realized-vol benchmark artifacts.
- `python scripts/render_readme_figures.py` regenerates the two README-only PNGs.

## Daily SPY snapshot accrual

The operational idea is simple: keep adding one SPY option-chain snapshot per weekday after the close so the repo gradually grows from a credible fixture demo into a fairer multi-date surface forecasting exercise.

The current checked-in scheduler helper is `scripts/install_daily_snapshot_cron.sh`, which targets a weekday `17:05` local run of `scripts/daily_spy_snapshot.py`. If you prefer `launchd`, the same command can be wrapped in a LaunchAgent plist such as `scripts/com.p3.daily-snapshot.plist` and scheduled for the same post-close window.

That accrual path matters because the real-data integration is already verified, but the live panel is still short. The cached `results/real_snapshot_mvp/summary.json` shows two snapshot dates and only one date with enough expiries for a usable surface, which is enough to validate ingestion and smile fitting but not enough for a serious time-series PCA or out-of-sample implied-vol forecasting exercise.

## Methodology highlights

- Gatheral SVI is the slice-level workhorse for parsimonious smile fitting.
- Gatheral-Jacquier SSVI is the no-arbitrage surface control layer.
- Bayer-Friz-Gatheral rBergomi is the rough-vol bridge from smile shape to variance forecasting ideas.
- Corsi HAR-RV is the transparent linear benchmark for realized-vol forecasting.
- Bollerslev GARCH(1,1) is the canonical conditional-variance comparator.
- Patton QLIKE is included because the realized-vol target is noisy and ranking forecasts under that noise needs more than squared error alone.
- Heston belongs in the background literature even though this repo does not calibrate Heston directly.

## Honest caveats

- The realized-vol horserace uses only `125` daily observations, so it is a workflow result before it is a strong empirical claim.
- The realized-vol target is annualized squared daily returns, not an intraday realized-variance estimate.
- Default-fixture PCA is informative, but a `99%` first component is mostly a level-factor story rather than a rich factor decomposition.
- The SSVI fixture broadens the factor mix, but it is still a stored fixture result rather than a long live-history result.
- The real snapshot path is verified, yet the current live panel is too short for meaningful surface forecasting.
- The rough-vol module is prototype-grade, and any Hurst-style inference from such a short realized-vol window should be treated as wide-error-bar evidence rather than as a settled estimate.
- Free data is a feature of this repo and a ceiling on how far the statistical claims should be pushed.

## Project structure

```text
.
|-- configs
|   |-- p3_config.yaml
|   |-- p3_fixture.yaml
|   \-- p3_snapshot.yaml
|-- data
|   \-- fixtures
|       \-- spy_option_history.csv
|-- docs
|   |-- TODO.md
|   \-- alpha_engine_trace
|-- results
|   |-- default_fixture_mvp
|   |   |-- calibration_table.csv
|   |   |-- cleaned_panel.csv
|   |   |-- forecast_metrics.csv
|   |   |-- no_arb_calendar_checks.csv
|   |   |-- no_arb_smile_checks.csv
|   |   |-- no_arb_summary.json
|   |   |-- pca_explained_variance.png
|   |   |-- pca_loadings.csv
|   |   |-- pca_scores.csv
|   |   |-- summary.json
|   |   |-- surface_grid.csv
|   |   |-- variance_swap_proxy.csv
|   |   \-- variance_swap_proxy.png
|   |-- fixture_ssvi
|   |   |-- calibration_table.csv
|   |   |-- cleaned_panel.csv
|   |   |-- forecast_metrics.csv
|   |   |-- no_arb_calendar_checks.csv
|   |   |-- no_arb_smile_checks.csv
|   |   |-- no_arb_summary.json
|   |   |-- pca_explained_variance.png
|   |   |-- pca_loadings.csv
|   |   |-- pca_scores.csv
|   |   |-- summary.json
|   |   |-- surface_grid.csv
|   |   |-- variance_swap_proxy.csv
|   |   \-- variance_swap_proxy.png
|   |-- forecast_horserace
|   |   |-- horserace_results.csv
|   |   |-- qlike_mse.png
|   |   \-- summary.json
|   |-- readme_figures
|   |   |-- har_vs_garch_losses.png
|   |   \-- svi_smile_fit.png
|   \-- real_snapshot_mvp
|       |-- calibration_table.csv
|       |-- cleaned_panel.csv
|       |-- no_arb_calendar_checks.csv
|       |-- no_arb_smile_checks.csv
|       |-- no_arb_summary.json
|       |-- summary.json
|       \-- surface_grid.csv
|-- scripts
|   |-- daily_spy_snapshot.py
|   |-- install_daily_snapshot_cron.sh
|   |-- render_readme_figures.py
|   \-- run_forecast_horserace.py
|-- src
|   \-- p3
|       |-- config.py
|       |-- daily_snapshot.py
|       |-- evaluation.py
|       |-- forecast_horserace.py
|       |-- forecaster.py
|       |-- garch.py
|       |-- no_arb_checks.py
|       |-- pipeline.py
|       |-- rbergomi.py
|       |-- realized_vol.py
|       |-- rough_vol_pipeline.py
|       |-- ssvi.py
|       |-- surface_pca.py
|       \-- svi_calibration.py
|-- tests
|   |-- test_daily_snapshot.py
|   |-- test_forecast_horserace.py
|   |-- test_garch.py
|   |-- test_no_arb_and_pca.py
|   |-- test_pipeline_integration.py
|   |-- test_rbergomi.py
|   |-- test_realized_vol.py
|   |-- test_rough_vol_pipeline.py
|   |-- test_ssvi.py
|   \-- test_svi_calibration.py
|-- LICENSE
|-- Makefile
|-- memo.md
|-- pyproject.toml
\-- README.md
```

## References

- Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. *Review of Financial Studies*.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. *Global Derivatives & Risk Management* presentation.
- Gatheral, J., and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*.
- Bayer, C., Friz, P., and Gatheral, J. (2016). Pricing under rough volatility. *Quantitative Finance*.
- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.

## Project context (sister repos)

This repo is project `P3` in a five-project quant research portfolio prepared for buy-side QR internship applications for Summer 2027. The sister repos are:

- [`p1_factor_research`](https://github.com/pdwi2020/p1_factor_research) — cross-sectional equity factor research on Russell 3000 with BARRA and Almgren-Chriss capacity.
- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker) — Avellaneda-Stoikov market making with an HJB derivation and queue-reactive Glosten-Milgrom layer.
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb) — S&P 500 statistical arbitrage with multiple-testing control and SPA / Reality Check validation.
- [`p5_gpu_mc_exotics`](https://github.com/pdwi2020/p5_gpu_mc_exotics) — GPU-accelerated Monte Carlo for exotic options on CUDA T4.

## License

MIT. See `LICENSE`.

## Data Sources

All data sourced from the X9 DuckDB catalog at `/Volumes/Crucial X9/data/catalog.duckdb`.

| View | Description |
|---|---|
| `binance_btc_trades` | Binance BTC spot trades (2017–2025, 75 GB) |
| `bybit_btc_lob` | Bybit L2 depth for realized vol estimation |
| `ff_famafrench_ff5_daily` | Fama-French factors for factor-adjusted vol |

Realized variance computed from trade tick data. Implied vol surface fitted to
DuckDB aggregated OHLCV. See `src/p3/data/` for loaders.
