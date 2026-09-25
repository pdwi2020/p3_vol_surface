# P3 — Volatility Surface Dynamics

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/pdwi2020/p3_vol_surface/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/pdwi2020/p3_vol_surface/actions/workflows/ci.yml)

Research question: **What drives SPY's implied-volatility surface, and does
implied volatility forecast realized volatility beyond HAR-type models?**

The historical surface statistics in this repository come from a **synthetic
test panel**, not observed SPY options. Real SPY option history, minute bars
and VIX are available locally for a separate research study. That study has
not yet been run with the revised construction methods.

## Current evidence

The stored real-data forecast comparison uses 125 SPY daily closes from
2025-10-10 through 2026-04-10, an initial window of 60 observations, and
annualized squared daily returns as its variance target. It is not a
five-minute realized-variance study. No significance tests have been run.

| Horizon | Model | MSE | QLIKE | Observations |
| ---: | --- | ---: | ---: | ---: |
| 1 | HAR | 1.6230e-03 | -3.5361 | 64 |
| 1 | GARCH | 1.5487e-03 | -3.5690 | 64 |
| 5 | HAR | 3.4571e-04 | -3.5546 | 60 |
| 5 | GARCH | 3.2469e-04 | -3.5503 | 60 |
| 22 | HAR | 1.4910e-04 | -3.6378 | 43 |
| 22 | GARCH | 1.2348e-04 | -3.6856 | 43 |

![Daily-return variance proxy forecast losses](results/forecast_horserace/qlike_mse.png)

## Synthetic pipeline check

`data/fixtures/synthetic_option_panel.csv` is a deterministic **synthetic**
test fixture. Its underlier is `SYN` and its source is `synthetic`.
`configs/p3_fixture.yaml` selects the explicit `synthetic_fixture` test mode.
The normal configuration selects real snapshot data and fails if it is
missing; it does not substitute generated observations.

Historical synthetic outputs had 80 dates and 320 fitted smiles. Their SVI
PCA shares were 99.07%, 0.84% and 0.09%; their SSVI shares were 89.14%,
10.60% and 0.26%. These measure recovery of the synthetic generator and
provide no evidence about SPY surface factors or trading performance.
New synthetic test plots identify themselves in their titles.

## Methods and code

- `src/p3/data_loader.py`: snapshot ingestion and the synthetic test fixture.
- `src/p3/implied_vol.py`: vectorized Black-76 inversion from bid/ask mids.
- `src/p3/forward.py`: put–call-parity forwards and discount factors.
- `src/p3/svi_calibration.py`: raw SVI fits in total variance.
- `src/p3/ssvi.py`: SSVI surface fitting with power-law and Heston-like phi.
- `src/p3/no_arb_checks.py`: butterfly and calendar diagnostics.
- `src/p3/surface_pca.py`: fixed tenor/moneyness grids and PCA of changes.
- `src/p3/forecast_horserace.py`: walk-forward HAR and GARCH comparisons.
- `src/p3/rbergomi.py`: rough-volatility pricing prototype.

Raw SVI uses `w(k) = a + b * (rho * (k-m) + sqrt((k-m)^2 + sigma^2))`.
The current PCA operates on changes in aligned total variance. The variance
signal is a diagnostic proxy, not a tradable variance-swap replication.
Heston is background literature; there is no Heston model calibration here.

### Quote construction

For each date and expiry, paired strikes within 10% of spot fit
`C-P = DF*(F-K)` by least squares. At least five distinct pairs are required.
Fits must satisfy `0.9 < DF <= 1.001` and `abs(log(F/S)) < 0.1`.
With too few pairs, the previous observed day's same-expiry carry and rate
may be reused for at most four calendar days. Fallback estimates cannot
seed another fallback. Missing or invalid estimates are rejected and counted.

Only puts with `K < F` and calls with `K >= F` enter calibration. IV comes
from a bracketed Black-76 solver on `(bid+ask)/2`; vendor IV remains a
comparison column. The filters require positive bids, noncrossed quotes,
relative spread at most 0.5, DTE from 7 through 730, strict price bounds,
and vega at least 1e-6. These thresholds live in `quote_filters`.
Maturity uses ACT/365, `k = log(K/F)`, and `w = IV²*T`.

Raw snapshot caches retain calls and puts so parity can be refitted on load.
Each pipeline run writes `forward_diagnostics.csv` and `quote_diagnostics.json`.
SPY early-exercise effects remain a limitation of these European-equivalent
IVs and parity estimates, including on out-of-the-money quotes.

### Calibration and arbitrage diagnostics

SVI and SSVI minimize squared total-variance residuals with mean-one weights.
`calibration.weighting` selects `vega` (the default) or `inverse_spread`
(`1 / max(ask-bid, spread_floor)²`). The default spread floor is 1e-6.
Reported fit RMSE remains unweighted; the objective records the weighted loss
plus any parameter penalties. The calibration table records the weighting mode.

Butterfly diagnostics evaluate Gatheral's analytic `g(k)` using exact SVI
derivatives on 801 points spanning at least `[-2, 2]`. They also check positive
total variance and admissible wing slopes. Calendar diagnostics compare total
variance across adjacent maturities and explicitly include `theta(T) = w(0,T)`.
The output tables and summary report failed-smile/date counts, grid-point
violations and ATM theta violations. Passing a finite grid is a diagnostic,
not a proof that every strike and maturity is arbitrage-free.

## Local verification

Paths are relative to the repository, not the shell's working directory.
`P3_DATA_DIR` overrides the local input root (default `data/`),
`P3_CACHE_DIR` overrides the generated-cache root (default `.cache/`), and
`P3_LAKE_DIR` selects a read-only historical-options directory with no default.
Environment settings take precedence over YAML path settings. The shipped
synthetic fixture remains in `data/fixtures/`, independently of external data.
Loading configuration does not create or modify any input directory.

For large runs, set `P3_CACHE_DIR` to a directory on a mounted data drive.
Snapshots downloaded by the optional utility live in `<cache>/<underlier>/`.
The daily-return horserace reads `<data>/real/snapshots/spot_history.csv`
unless `--spot-csv` is supplied.

```bash
python3 -m venv .venv
make install PYTHON=.venv/bin/python
make lint PYTHON=.venv/bin/python
make test PYTHON=.venv/bin/python
```

Python 3.11 and 3.12 are the CI matrix. Dependencies are installed before
offline tests run; the tests themselves need no network, external drive,
or market data. Network and historical-data tests are opt-in with
`--run-network` and `--run-lake`; the latter also requires `P3_LAKE_DIR`.
Ordinary tests clear external data-path settings and reject socket connections.
The Makefile limits numerical libraries to one thread by default.

For a fully offline installation, first prepare wheels on a connected machine
with the same Python version and platform:

```bash
python -m pip wheel --wheel-dir .cache/wheels '.[dev]' 'setuptools>=68' wheel
PIP_NO_INDEX=1 PIP_FIND_LINKS="$PWD/.cache/wheels" make install PYTHON=.venv/bin/python
```

Available commands (override `CONFIG` to select an existing configuration):

- `make surfaces`: cleaned quotes, calibrated smiles and arbitrage diagnostics.
- `make data`: stream historical inputs into the configured cache and publish
  data-quality and cross-source checks; see [data conventions](docs/data_layer.md).
  `DATA_ARGS='--stage ingest'` stops after raw normalized caches.
- `make pca`: surface construction plus PCA, without forecasting.
- `make research-surfaces`: registered historical SVI/SSVI fits and surface
  PCA, with daily checkpoints in `P3_CACHE_DIR`. Use
  `SURFACE_RESEARCH_ARGS='--limit 3'` for a benchmark or `--publish` for the
  complete 2019–2024 sample.
- `make research-implied`: observed-only and interior-SVI-filled 30-day
  variance strips, using compatible historical surface checkpoints. Use
  `IMPLIED_RESEARCH_ARGS='--limit 3'` for a benchmark or `--publish` for the
  complete sample. Daily series and expiry diagnostics remain in the cache;
  only the small VIX comparison table is published. Missing brackets remain
  missing, and neither variant extrapolates strike tails. This is a
  finite-strike SPY approximation, not an exact SPX VIX reconstruction; see
  the [registered design](docs/preregistration.md#c-thirty-day-implied-variance).
- `make run`: the full existing surface/forecast diagnostic pipeline.
- `make horserace`: the daily-return HAR/GARCH comparison;
  `HORSERACE_ARGS` passes script options.
- `make research-forecasts`: the registered 2010–2021 daily-RV forecast
  comparison at 1, 5 and 22 sessions, with per-origin recovery checkpoints.
  Requires verified minute/VIX caches and a complete `research-implied`
  run. Use `FORECAST_RESEARCH_ARGS='--start 2021-05-03 --limit 3'` for a
  short benchmark or `FORECAST_RESEARCH_ARGS='--publish'` for the full
  sample. Detailed forecasts stay in the cache; only the small common-date
  loss, DM and MCS table is published. The observed-only SPY-IV secondary
  model retains the 252-label minimum; inadequate samples stay unavailable.
- `make rough`: the rough-volatility prototype, requiring its local inputs.
- `make vrp`: ex-post implied-minus-realized variance and monthly
  settlement-only cash diagnostics, including an overnight sensitivity.
  Requires verified minute/VIX caches and a complete `research-implied`
  run. Use `VRP_RESEARCH_ARGS='--publish'` for the registered sample or
  `VRP_RESEARCH_ARGS='--end 2010-03-31'` for a partial run. Missing payments
  remain unavailable; cash drawdowns are not marked-to-market performance.
- `make figures`: figures from saved results; missing inputs are errors.
- `make research`: reserved for the combined historical-data research
  workflow; it currently exits nonzero with an explicit unavailable status.
- `make clean`: remove build and test-tool artifacts; preserve data, research
  caches, virtual environments and results.

Only named small tables/JSON files and figure formats under `results/published/`
are eligible for new tracking. Raw inputs, parquet caches and other new result
directories remain ignored. The two historical figures already tracked are
retained until their replacements are available.

The synthetic fixture is used by offline tests. Real-data commands require
their own local input files. For the saved daily-return comparison:

```bash
PYTHONPATH=src python scripts/run_forecast_horserace.py \
  --spot-csv data/real/snapshots/spot_history.csv \
  --out-dir results/forecast_horserace
```

## Optional SPY snapshots

`scripts/daily_spy_snapshot.py` is an optional one-shot download utility.
The available archive contains two snapshots, dated 2026-04-09 and
2026-04-10. The old accrual log contains one skipped entry; there is no
evidence of a functioning daily collection schedule. Those two dates are
insufficient for surface PCA or out-of-sample surface forecasting.

## Data sources and limitations

- Kaggle: “S&P 500 Options (SPY) Implied Volatility 2019–24”.
- Kaggle/optionsDX: “SPY Daily EOD Options Quotes 2020–2022”.
- Kaggle: “SPY 1-minute data”, ending in May 2021.
- FRED: VIXCLS.
- Optional yfinance SPY snapshots and daily closes.
- The tracked `SYN` fixture is synthetic and for tests only.

Raw market data are local and excluded from Git. Presence of a source does
not establish that it has passed data-quality validation. SPY options are
American: early exercise and dividends can affect put–call parity and
European-model implied volatility. Historical coverage and quote-quality
validation remain prerequisites for empirical research claims.

## References

- Gatheral (2004), *A parsimonious arbitrage-free implied volatility parameterization*.
- Gatheral and Jacquier (2014), [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646).
- Cont and da Fonseca (2002), *Dynamics of implied volatility surfaces*.
- Bayer, Friz and Gatheral (2016), *Pricing under rough volatility*.
- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*.
- Bollerslev (1986), *Generalized Autoregressive Conditional Heteroskedasticity*.
- Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*.
- Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility* (background only).

MIT license. See [LICENSE](LICENSE).
