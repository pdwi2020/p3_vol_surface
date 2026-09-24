# Forecast research primitives

The study design is fixed in [preregistration.md](preregistration.md).
`p3.research` implements the calendar, forecasting and comparison layer.
The [surface study](surface_research.md) has its own checkpointed command.
The complete historical study is not yet implemented: `make research`
remains unavailable until implied variance, VRP and roughness are connected.

## Session alignment

`align_daily(frame, start, end)` requires a sorted, unique, timezone-naive
midnight `DatetimeIndex`. It returns the full XNYS session grid, excluded
source rows with reasons, and the installed exchange-calendar version.
Missing sessions are rows with missing values, not filled observations.
Dates outside the requested window and dates on exchange closures are
reported separately. Other primitives reject an index that omits an
interior session or includes a non-session date.

`session_returns(close)` computes consecutive-session log returns only
when both closes are finite and positive. Recompute returns after session
alignment instead of retaining a return that bridges a missing session.
`future_mean(rv, h)` requires all h observations after the origin; the
origin itself is excluded. Its final h rows remain missing.

## Forecasts

`regression_forecasts` accepts daily, nonannualized RV and one of:

| Model | Additional input | Predictor transformation |
| --- | --- | --- |
| HAR-RV | None | Daily RV and last 5/22-session means |
| HARQ | Daily realized quarticity `rq` | RV times square root of RQ |
| HAR+VIX | Index points `vix` | (VIX/100)^2 / 252 |
| HAR+SPY-IV30 | Annualized implied variance `spy_iv30` | Implied variance / 252 |

Every additional input must have the identical complete session index.
Defaults require 252 matured labels and origins on or after 2010-01-01.
For an origin at row t, the last eligible training origin is t-h, not t-1
for every horizon. Scaling is estimated separately from each training
sample. End-of-sample forecasts are retained even if their actual targets
cannot yet be observed.

Returned rows contain raw and floored daily-variance forecasts, training
count, matrix rank, last training origin, last label session and status.
Missing predictors and failed fits produce missing forecasts with an
explicit status. Rank-deficient least squares remains the minimum-norm
solution, with its rank reported.

`garch_forecasts` uses the same daily-variance target units and fits once
per origin for all requested horizons. It requires the most recent
contiguous return history to contain 252 observations. The first step uses
the last observed residual and conditional variance; later steps use
persistence. Optimizer failure excludes the forecast and is recorded.
The older `forecast_horserace.garch_h_step` wrapper retains its annualized
output convention, with the first-step recursion corrected and a
`fit_success` diagnostic added. Its legacy fallback is not used as a valid
fit in the research comparison.

## Comparison and inference

`pointwise_losses` returns date-by-model MSE or QLIKE without dropping rows.
Invalid actuals or forecasts remain missing. `compare_models` accepts an
explicitly selected model group and scores every model on the same common
origins. It returns individual availability, common start/end dates and
counts, mean losses, pairwise DM tests, Holm adjustments and the 10% MCS.
Pass separate groups for the registered primary and secondary comparisons.

DM preserves the original session positions for HAC products. Each
autocovariance divides its finite-pair product sum by the number of finite
loss differences; absent pairs contribute no product. The Bartlett lag is
h. Positive statistics indicate greater loss for the first model.

MCS uses the longest contiguous common segment, earliest on ties, and
reports how many other common origins were excluded. Defaults are method
R, 1,000 stationary-bootstrap replications, seed 1729, and block length
max(h, ceil(sqrt(n))). Exact duplicate loss columns are grouped and mapped
back to all original names. Insufficient samples, degeneracy and bootstrap
failures are unavailable results, not evidence of model equivalence.
Exactly equal sequences are explicitly labelled with p-value one.

All tests are offline and use synthetic observations. They check known
formulas, exchange closures, retained gaps, unavailable results, bootstrap
reproducibility, and invariance of current forecasts when future data are
changed. Numeric library threads are limited by the existing Makefile.
