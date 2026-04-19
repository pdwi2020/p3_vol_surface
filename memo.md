# P3 Research Memo

## 1. Objective

Project 3 implements a free-data MVP for volatility-surface dynamics and forecasting. The target problem is the one originally sketched for a later MFE phase: calibrate daily implied-volatility smiles, represent the full surface in a stable lower-dimensional form, forecast next-period surface moves, and translate those forecasts into a variance-linked trading diagnostic. The difference is scope discipline. This MVP uses `SPY` and a bundled offline history so that the project is runnable today, while preserving a data schema and model pipeline that can later be swapped onto institutional `SPX` data with minimal structural change.

The design goal was not “best possible predictive accuracy on free data.” The design goal was a credible, reproducible research repo that demonstrates the right modeling stack: point-in-time option-panel normalization, raw SVI calibration, static no-arbitrage diagnostics, aligned-surface PCA, small benchmark forecasters, and an explicit implied-versus-realized variance signal interpretation.

## 2. Data and Schema

The project standardizes every option observation into one schema:

- `date`, `underlier`, `expiration`, `dte`, `option_type`, `strike`, `bid`, `ask`, `mid`, `implied_vol`, `spot`, `forward`, `log_moneyness`, `ttm`, `volume`, `open_interest`, `source`

There are three data modes.

1. `fixture_history`
   The default mode. A deterministic multi-date `SPY` option panel is bundled in the repo at [`data/fixtures/spy_option_history.csv`](/Volumes/Crucial%20X9/projects/p3_vol_surface/data/fixtures/spy_option_history.csv). This keeps `make run` fully offline and reproducible.
2. `snapshot_cache`
   A free/public live mode driven by `yfinance`. `make download` fetches the current `SPY` option chain snapshot, normalizes it, and stores it under `/Volumes/Crucial X9/data/market_data/p3/spy/`.
3. `synthetic`
   A deterministic generator for tests and development.

The current free-data path uses a simple forward proxy:

`F = S * exp((r - q) * ttm)`

with the default config setting `r = q = 0`. That is intentionally documented as an MVP approximation. It is acceptable for a reproducible `SPY` prototype and unacceptable as the final answer for institutional `SPX` research.

## 3. Methodology

### 3.1 SVI Calibration

Each date and expiry slice is calibrated independently using raw SVI total variance:

`w(k) = a + b * {rho * (k - m) + sqrt((k - m)^2 + sigma^2)}`

where `k = log(K / F)`.

Calibration is done with constrained SciPy optimization (`SLSQP`). The objective minimizes mean squared error between observed total variance and fitted total variance. Bounds are enforced on all five parameters, and an additional penalty discourages negative total variance or clearly invalid parameter combinations.

### 3.2 Static No-Arbitrage Checks

Two numerical checks are implemented.

- Butterfly: on a dense log-moneyness grid, the fitted surface is converted to Black call prices and checked for non-negative second derivative with respect to strike.
- Calendar: for each date, fitted total variance is evaluated on a dense grid and checked for monotonicity across maturities.

The checks are not symbolic proofs of global no-arbitrage. They are dense numerical diagnostics designed for a research workflow. For the bundled fixture run, both pass rates are 100%.

### 3.3 Surface Representation

The pipeline does not run PCA on raw SVI parameter vectors. That representation is unstable when listed expiries vary through time. Instead, the fitted smiles are evaluated on a fixed tenor-by-log-moneyness grid, producing a stable surface matrix. PCA is then fit on daily changes in that aligned total-variance surface.

This is the key modeling choice in the repo. It makes the factor representation more interpretable and more portable across data vendors.

### 3.4 Forecasting

Three baseline models are included.

- AR(1): linear forecast from the current PCA-factor move
- HAR-style: current move plus short-, medium-, and long-window averages
- MLP: a small feed-forward network on lagged factor moves

The target is explicit: predict next-period PCA factor moves, reconstruct the next surface from those predicted moves, and compare the predicted surface against the realized next surface.

### 3.5 Variance-Swap-Style Proxy

The project keeps the full vol-signal layer in scope, but does so honestly. The trading output is a proxy, not a production replication.

The proxy works as follows:

1. Use the fitted surface to infer current implied variance at the target tenor and near-ATM moneyness.
2. Forecast the next-period implied variance using the predicted surface.
3. Form a long or short variance signal from the predicted change in implied variance.
4. Compare that signal against future realized variance from underlying returns.

This is a valid research diagnostic for whether surface forecasts line up with future realized variance. It is not a claim that the repo is pricing, hedging, and trading an institutional variance swap correctly.

## 4. Default Fixture Results

The default run is written to [`results/default_fixture_mvp`](/Volumes/Crucial%20X9/projects/p3_vol_surface/results/default_fixture_mvp).

Headline metrics from [`summary.json`](/Volumes/Crucial%20X9/projects/p3_vol_surface/results/default_fixture_mvp/summary.json):

- 5,760 option rows
- 80 surface dates
- 320 calibrated smiles
- 100% butterfly pass rate
- 100% calendar pass rate
- PCA explained variance ratios of `99.07%`, `0.84%`, and `0.09%`

The first principal component dominates because the bundled history was intentionally constructed to be smooth and level-driven. That is desirable for the MVP because it makes the full pipeline stable and clearly interpretable. It also means the default fixture is easier than real options history.

Forecast results from [`forecast_metrics.csv`](/Volumes/Crucial%20X9/projects/p3_vol_surface/results/default_fixture_mvp/forecast_metrics.csv):

- `mlp`: factor RMSE `4.0347`, directional accuracy `0.5000`, surface RMSE `9.12e-05`
- `ar1`: factor RMSE `4.1718`, directional accuracy `0.5278`, surface RMSE `9.39e-05`, variance-proxy Sharpe `0.1321`
- `har`: factor RMSE `5.1783`, directional accuracy `0.5185`, surface RMSE `1.1667e-04`

The ranking is instructive. The MLP wins on surface reconstruction error, but the AR(1) model produces the best directional variance-proxy result. That split is useful rather than awkward. It shows that low surface RMSE and a stronger variance-linked signal are related but not identical objectives.

## 5. What Worked

The strongest part of the MVP is the representation layer.

- The option panel is normalized into a stable schema regardless of source.
- Raw SVI calibration runs end to end on every smile in the default run.
- Numerical no-arbitrage diagnostics are explicit and persisted as artifacts.
- PCA is applied to an aligned surface grid rather than unstable parameter vectors.
- The full forecast-to-signal path exists and is reproducible.

From a research-repo perspective, this is enough to discuss methodology clearly in interviews and enough to extend later without rewriting the project from scratch.

## 6. What Did Not Work Perfectly

The live free/public snapshot path is operational but intentionally weak. On the latest smoke run, `make download` succeeded and wrote a cache under `/Volumes/Crucial X9/data/market_data/p3/spy/`, but only a handful of quotes survived the current cleaning pass. That is not a bug in the offline research pipeline. It is a direct consequence of relying on single-date public snapshots for a task that really wants a dense historical options database.

The variance-proxy outputs are also modest. That is expected. The proxy is deliberately simple, the fixture is smooth, and no attempt was made to overfit a large predictive model onto a toy history just to manufacture a better Sharpe.

## 7. Limitations

- The MVP is `SPY`, not `SPX`.
- The live-data path is snapshot-based, not historical options backfill.
- Rates and dividends are proxied rather than sourced from a proper term structure.
- The no-arbitrage checks are dense numerical diagnostics, not full symbolic guarantees.
- The variance-swap path is a signal proxy, not a production replication framework.
- The drive-level contract still says “Python 3.11 via uv,” while the shared env used here is Python `3.14.3`.

These limitations are acceptable for the first milestone because none of them force a redesign of the pipeline. They are data-quality and calibration-quality upgrades, not architecture failures.

## 8. Next Upgrade Path

The clean next step is not adding more complexity on free data. The clean next step is replacing the loader layer with institutional `SPX` history and adding proper rate/dividend inputs. Once that is done, the same pipeline can be re-run with tighter calibration thresholds, richer forecast features such as realized-vol and VIX-term-structure inputs, and a more faithful variance replication design.

That is exactly what the current repo was meant to enable: a first implementation that is honest, runnable, and structurally correct enough to survive the eventual data upgrade.

## Section: HAR-RV vs GARCH(1,1) Realized-Vol Horserace

The implied-vol forecasting story in this project is still gated by calendar accrual: the daily-snapshot cron needs to build out at least roughly 30 trading days before the multi-date PCA layer becomes a fair out-of-sample forecasting exercise. The realized-vol horserace is useful precisely because it does not depend on that accrual. It runs today on the existing SPY daily spot history already in the repo and demonstrates the same research pattern the implied-vol work will use later: two economically standard models, a walk-forward backtest, and comparison under loss functions that are defensible for noisy volatility targets.

The setup is intentionally simple and reproducible. Using the SPY spot file now on disk, the sample is 125 trading days from October 10, 2025 through April 10, 2026. Daily log returns generate a realized-variance proxy via squared daily returns annualized by 252. The walk-forward loop uses `initial_window=60` and horizons `(1, 5, 22)`. HAR-RV follows Corsi (2009): lagged daily, weekly, and monthly realized-vol averages enter an OLS regression, with the target defined as the future average realized variance over the forecast horizon. GARCH(1,1) follows Bollerslev (1986): returns feed the existing `GARCH11` estimator and the fitted variance is iterated forward using the closed-form recursion, then averaged over the same horizon window.

Two loss functions are reported. MSE is the standard squared-error benchmark. QLIKE follows Patton (2011) and is the more relevant ranking metric here because the realized-vol target is only a proxy. QLIKE is robust to comparison under noisy volatility proxies and penalizes underprediction more sharply, which is desirable in a risk-management setting where missing a volatility pickup is usually worse than slightly overestimating it.

| Horizon | Model | MSE | QLIKE | n_obs |
| --- | --- | ---: | ---: | ---: |
| 1 | HAR | 1.6230e-03 | -3.5361 | 64 |
| 1 | GARCH | 1.5487e-03 | -3.5690 | 64 |
| 5 | HAR | 3.4571e-04 | -3.5546 | 60 |
| 5 | GARCH | 3.2469e-04 | -3.5503 | 60 |
| 22 | HAR | 1.4910e-04 | -3.6378 | 43 |
| 22 | GARCH | 1.2348e-04 | -3.6856 | 43 |

The honest interpretation is narrow. With only 125 daily observations, none of these gaps should be oversold; a Diebold-Mariano test would be unlikely to treat the horizon-by-horizon differences as statistically strong at conventional levels. The durable contribution is methodological. The repo now has a clean two-model horserace template that will transfer directly to the implied-vol PCA factor setting once the daily surface history is long enough. It is also important to be explicit about data quality: the target here is a squared-daily-return proxy, which is noisier than true intraday realized variance. P3 already has an intraday-RV path in `realized_variance`, but there is no intraday dataset in the repo yet. That is a data limitation, not a weakness in the evaluation design.
