# P3 — Volatility Surface Dynamics (SVI · SSVI · rBergomi · HAR-RV vs GARCH)

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/) [![Tests](https://img.shields.io/badge/tests-55%20passing%2C%202%20skipped-brightgreen.svg)](tests/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![Data](https://img.shields.io/badge/data-SPY%20fixtures%20%2B%20daily%20accrual-informational.svg)](#daily-spy-snapshot-accrual)

> A free-data SPY volatility research repo that calibrates smiles, compresses surface moves into PCA factors, and benchmarks realized-vol forecasts without pretending a 125-day sample is enough to settle the question.

## TL;DR

- Default-fixture PCA is almost entirely a level factor: PC1 explains 99.07% of aligned surface variance.
- The no-arbitrage SSVI fixture is flatter and more two-factor: PC1 is 89.14% and PC2 is 10.60%.
- HAR-RV and GARCH(1,1) run a close horserace on the 125-trading-day SPY realized-variance proxy from October 10, 2025 through April 10, 2026; GARCH wins at `h=1` and `h=22`, while `h=5` splits MSE and QLIKE.
- The implied-vol panel can keep accruing through a weekday macOS background job that snapshots SPY option chains after the close.

![PCA explained variance — SSVI fixture](results/fixture_ssvi/pca_explained_variance.png)

## Background

Volatility-surface work is easiest to oversell when the modeling stack is broad and the data window is short. P3 is built to do the opposite. The repo keeps the workflow modular: raw-smile calibration, no-arbitrage surface control, rough-vol prototyping, PCA compression, and a separate realized-vol forecasting benchmark.

The smile side starts with raw SVI slices on total variance. Those slices are then placed into a fixed log-moneyness by tenor grid so that PCA is run on a stable surface representation rather than on unstable parameter vectors. That is the right object if the question is how implied-vol surfaces move through time rather than how one day's calibration parameters happened to be labeled.

The realized-vol side is deliberately simpler. The repo compares HAR-RV and GARCH(1,1) on a walk-forward SPY variance proxy because that experiment is already available with current data. It does not depend on waiting for a larger panel of daily option snapshots, so it provides an honest benchmark while the longer-horizon implied-vol history is still growing.

At repo level, the current stored fixture run contains:

- `5,760` option rows.
- `80` surface dates.
- `320` calibrated smiles.
- `100%` butterfly and calendar pass rates in the stored fixture summaries.
- Best default-fixture surface RMSE of `9.12e-05` in `results/default_fixture_mvp/forecast_metrics.csv`.

## Methods

### SVI smile calibration

P3 fits raw SVI on total variance slice by slice:

```text
w(k) = a + b * [rho * (k - m) + sqrt((k - m)^2 + sigma^2)]
```

where `k` is log-moneyness and `w(k)` is total variance. In the stored fixture runs, the calibrated smiles are written to `results/*/calibration_table.csv`, and the renderer used for this README pulls a real saved slice from there when possible.

### SSVI surface control

SSVI gives the project a no-arbitrage surface envelope rather than a collection of independent smiles. In practice, that matters because PCA on a fixed tenor-by-log-moneyness grid is only as credible as the consistency of the surfaces being compared across dates.

### rBergomi prototype

The rough-vol component is intentionally prototype-grade. It is useful as a structural bridge from smile calibration to variance forecasting, but it is not presented here as a production calibration engine or as a statistically tight estimate of the Hurst parameter.

### HAR-RV and GARCH(1,1)

The forecasting benchmark uses a walk-forward design with `initial_window=60` and horizons `(1, 5, 22)`. HAR-RV follows Corsi (2009): daily, weekly, and monthly realized-vol averages enter a linear regression. GARCH(1,1) follows Bollerslev (1986): returns feed a conditional-variance recursion that is then iterated forward over the same horizon.

### Loss functions

The repo reports both MSE and QLIKE:

```text
QLIKE(actual, forecast) = log(forecast) + actual / forecast - 1
```

QLIKE matters here because the target is a realized-variance proxy rather than true latent variance. That is the reason the README highlights both losses rather than only the easier-to-read MSE chart.

## Headline figures

### Example SVI smile fit

This figure uses a saved slice from `results/default_fixture_mvp/` when it is present. If those files are absent, `scripts/render_readme_figures.py` falls back to a synthetic five-strike slice with plausible SVI parameters.

![SVI smile fit](results/readme_figures/svi_smile_fit.png)

### PCA of implied-vol surface

The default fixture is nearly one-factor. The SSVI fixture is still dominated by the first factor, but not to the same extent.

![PCA explained variance — default fixture](results/default_fixture_mvp/pca_explained_variance.png)
![PCA explained variance — SSVI fixture](results/fixture_ssvi/pca_explained_variance.png)

### Variance-swap proxy term structure

These plots are useful because they connect the fitted surface story to a more directly variance-linked object.

![Variance swap proxy — default fixture](results/default_fixture_mvp/variance_swap_proxy.png)
![Variance swap proxy — SSVI fixture](results/fixture_ssvi/variance_swap_proxy.png)

### HAR-RV vs GARCH(1,1) horserace

The existing repo plot shows the aggregate two-panel comparison. The new README figure makes the horizon-by-horizon split explicit:

![QLIKE and MSE losses](results/forecast_horserace/qlike_mse.png)
![HAR vs GARCH losses by horizon](results/readme_figures/har_vs_garch_losses.png)

Numerically, the cached results are:

- `h=1`: GARCH beats HAR on both MSE (`1.5487e-03` vs `1.6230e-03`) and QLIKE (`-3.5690` vs `-3.5361`).
- `h=5`: GARCH has the lower MSE (`3.2469e-04` vs `3.4571e-04`), while HAR has the slightly better QLIKE (`-3.5546` vs `-3.5503`).
- `h=22`: GARCH again wins both MSE (`1.2348e-04` vs `1.4910e-04`) and QLIKE (`-3.6856` vs `-3.6378`).

## What's in the repo

- `src/p3/svi_calibration.py` fits raw SVI smiles on total variance.
- `src/p3/ssvi.py` calibrates and evaluates no-arbitrage SSVI surfaces.
- `src/p3/rbergomi.py` and `src/p3/rough_vol_pipeline.py` hold the rough-vol prototype.
- `src/p3/surface_pca.py` aligns surfaces and computes PCA.
- `src/p3/forecast_horserace.py` runs the HAR-RV vs GARCH(1,1) walk-forward comparison.
- `src/p3/daily_snapshot.py` and `scripts/daily_spy_snapshot.py` handle incremental SPY snapshot accrual.
- `results/default_fixture_mvp/`, `results/fixture_ssvi/`, and `results/forecast_horserace/` contain the stored outputs referenced in this README.
- `scripts/render_readme_figures.py` regenerates the two README-specific PNGs.

High-level tree:

```text
p3_vol_surface/
|-- configs/
|-- data/
|   \-- fixtures/
|-- docs/
|-- results/
|   |-- default_fixture_mvp/
|   |-- fixture_ssvi/
|   |-- forecast_horserace/
|   \-- readme_figures/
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

- `make backtest` is an alias for `make run`.
- `make download` fetches the current SPY snapshot path used by the data loader.
- `python scripts/run_forecast_horserace.py` regenerates the realized-vol benchmark artifacts.
- `python scripts/render_readme_figures.py` rewrites the two README-specific PNGs.

## Daily SPY snapshot accrual

The intended operating model is a weekday macOS background job that fetches SPY option chains after the close at `17:05` local time.

The repo currently checks in `scripts/install_daily_snapshot_cron.sh`, which prints the exact cron entry used for that schedule and appends logs under `data/spy_snapshots/`. If you prefer `launchd`, the same command can be moved into a LaunchAgent, but the plist itself is not currently checked in here.

That matters for the research roadmap because the implied-vol PCA forecasting story needs more multi-date surface history than the bundled fixtures alone provide. The daily accrual path is how the panel grows from a good static demo into a fairer out-of-sample surface experiment.

## Methodology highlights

- Gatheral SVI is used for parsimonious smile fitting at the slice level.
- Gatheral-Jacquier SSVI is used to impose static no-arbitrage structure across the surface.
- Bayer-Friz-Gatheral rBergomi appears as the rough-vol bridge from smile geometry to variance forecasting.
- Corsi HAR-RV is the transparent benchmark that uses daily, weekly, and monthly realized-vol information.
- Bollerslev GARCH(1,1) is the canonical conditional-variance competitor.
- Patton QLIKE is included because the realized-vol target is noisy and underprediction should be penalized more sharply than a symmetric loss alone would imply.
- Heston is relevant as the classic stochastic-vol benchmark in the background literature, even though P3 does not calibrate Heston directly.

## Honest caveats

- The realized-vol horserace uses only `125` daily observations from October 10, 2025 through April 10, 2026, so the result is more about workflow credibility than about a definitive empirical ranking.
- The forecasting target is a squared-return realized-variance proxy, not intraday realized variance.
- Default-fixture PCA is dominated by a level factor, which is informative but not especially subtle.
- The SSVI fixture usefully broadens the factor mix, but it is still a fixture result rather than a large live history.
- The rough-vol module is a prototype and should be read that way.
- Free data is a feature of this repo, but it is also a ceiling on how far the empirical claims should be pushed.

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
|   |   |-- pca_explained_variance.png
|   |   |-- summary.json
|   |   \-- variance_swap_proxy.png
|   |-- fixture_ssvi
|   |   |-- calibration_table.csv
|   |   |-- cleaned_panel.csv
|   |   |-- pca_explained_variance.png
|   |   |-- summary.json
|   |   \-- variance_swap_proxy.png
|   |-- forecast_horserace
|   |   |-- horserace_results.csv
|   |   |-- qlike_mse.png
|   |   \-- summary.json
|   \-- readme_figures
|       |-- har_vs_garch_losses.png
|       \-- svi_smile_fit.png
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
