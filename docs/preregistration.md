# Surface and volatility study: pre-registration

## Timing and question

This design is committed before running the revised historical research
studies. Data-quality diagnostics are already known; this is not a claim
that the raw data or earlier prototype results were unseen. Any subsequent
change to this design requires a dated amendment committed before the
affected result is recomputed. Report deviations and unsuccessful studies.

Question: **What drives SPY's implied-volatility surface, and does implied
volatility (the surface and VIX) forecast realized volatility beyond
HAR-type models?** No sign, ranking, significance or profitability outcome
is assumed. Synthetic observations are restricted to offline tests.

## Samples, information sets and missing observations

- Surface sample: requested dates 2019-01-01 through 2024-12-31, using the
  Kaggle SPY daily chains. optionsDX is a source check, not a replacement
  selected after looking at model performance.
- Five-minute realized variance (RV): 2008-01-22 through 2021-05-06.
  Primary RV, bipower variation and realized quarticity (RQ) use the
  complete regular-session observations from the data layer. Partial sums
  are diagnostics only. Complete half-day candidates remain included and
  are flagged; no rescaling to a full day is performed.
- VIX: 2010-01-01 through the RV sample end for forecasting and the variance
  risk premium (VRP); through 2024 for contemporaneous surface validation.
- Reindex daily research inputs to an explicit XNYS session calendar using
  `exchange_calendars`, recording its version. Keep missing sessions as
  missing rows, and flag source observations on non-session dates. Do not
  use a weekday-only calendar or silently compress missing dates.
- An origin is the end of session t after the local end-of-day predictors
  are available. The target is the mean RV over sessions t+1 through t+h,
  for h in {1, 5, 22}. Training at origin t may use only labels whose final
  session is at or before t. No revised-data or publication-time archive
  is available, so this is a historical end-of-day study, not a claim of
  implementable trading at the closing auction.
- A target, lag average or feature requiring a missing observation remains
  missing. No forward-fill, backward-fill or interpolation of daily RV,
  RQ, VIX, spot, fitted surfaces or forecasts is permitted.
- Forecast training expands from the beginning of the available history;
  the earliest out-of-sample origin is 2010-01-01. Require at least 252
  complete, matured training labels for each regression and 252 returns
  for GARCH. VIX starts in 2010, so HAR+VIX necessarily starts later.
  Report the actual first and last forecast origin and sample count.

The data layer retains only 72 of 250 observed dates in 2023 and 6 of 252
in 2024 with five or more usable expiries. Missing spot references affect
55 and 94 dates respectively. These limits are known before research.
Keep the existing filters; do not relax parity bounds or substitute vendor
IV to repair coverage. A full-grid surface or subperiod result can be
unavailable. Do not describe a selected subset as a complete six-year study.
Spot proxies remain labelled and are never used as underlying returns.

## A. Surface construction and diagnostics

Use the Phase 3 price-derived OTM panel: bid > 0, noncrossed quotes, relative
spread <= 0.5, vega >= 1e-6 and 7 <= DTE <= 730. Parity requires five paired
strikes within 10% of the spot reference, 0.9 < DF <= 1.001, and
abs(log(F/S)) < 0.1. The existing causal previous-day fallback stays fixed.
Maturity is ACT/365. SPY American exercise and dividend effects remain
limitations of the European-equivalent prices and forwards.

Fit raw SVI separately for each eligible expiry with at least seven distinct
strikes, using mean-one vega weights, SLSQP, 200 iterations and the existing
initialization. Bounds are a in [0.0001, 0.25], b in [0.001, 2], rho in
[-0.999, 0.999], m in [-1, 1], and sigma in [0.01, 1]. Fit each date's SSVI
with at least five usable expiries, the existing monotone ATM-total-variance
projection, and power-law phi(theta) = eta * theta**(-gamma). Use the existing
rho bounds, eta in [1e-6, 50], gamma in [1e-6, 0.499], initial rho=-0.4,
eta=0.8, gamma=0.25, and 200 SLSQP iterations. No data-dependent model search.

Only converged, finite positive fits enter downstream studies. Count and
retain unsuccessful-fit diagnostics separately; initial-parameter fallback
is not a successful calibration. Report unweighted IV RMSE in vol points,
quote counts and failures in DTE buckets [7,30], (30,90], (90,180],
(180,365], (365,730]. Butterfly tests use analytic g(k) on at least 801 points
over [-2,2], plus positive-variance and wing checks. Calendar diagnostics
compare adjacent maturities and ATM total variance. Report violation counts
and denominators, without claiming that a finite grid proves absence of
arbitrage. Persist theta(T), rho and phi(T), and raw SVI parameters in cache.

## B. Surface PCA

Evaluate SSVI implied volatility, not total variance, on
k = {-0.30,-0.25,...,0.20} and T = {30,60,90,180,365}/365. Interpolate the
monotone theta curve using the existing PCHIP method, but require the target
maturities to lie inside the fitted maturity range; do not use its endpoint
clipping as maturity extrapolation. Flag grid strikes beyond observed quote
support as model extrapolation and report their fraction.

Use complete grid vectors and changes between consecutive XNYS sessions.
Do not difference across a missing surface. Center each grid coordinate;
do not standardize coordinates to unit variance. Report the first three
components, their shares, all loadings and the residual variance share.
Fit separately for the full sample, 2019-2021, 2022-2024, and February-April
2020, requiring at least 30 complete consecutive-session changes per group.
Unavailable groups retain counts and an unavailable status. Component signs
are set by a positive largest-absolute loading; subperiod comparisons use
absolute loading correlations and principal angles, not assumed PC labels.
No qualitative component interpretation is inserted into the results.

## C. Thirty-day implied variance

Compute a Cboe-style discrete OTM strip integral with expiry-specific parity
F and DF, delta-K strike spacing and the (F/K0-1)**2/T correction. K0 is the
largest observed strike not above F; require valid call and put mids at K0
and average them there. Use puts below and calls above K0. Retain the
project's quote-quality restrictions and report finite strike truncation.
This is a SPY approximation, not an exact reconstruction of the SPX VIX.

Choose the nearest eligible expiries bracketing 30 calendar days, within
7-60 DTE; an exact 30-day expiry is sufficient. Require seven distinct
strikes with at least two on either side of K0. Interpolate total variance
T*sigma_squared to 30/365, then divide by 30/365. Do not extrapolate tenor.
Report missing brackets or invalid/negative integrals, never clip them to
create observations.

Report two series: observed quotes only, and SVI-filled interior gaps. For
the latter, use a grid at the median positive observed strike spacing
between the minimum and maximum retained strikes, merging original strikes
and K0. Preserve observed prices and fill only absent strikes from a
converged, butterfly-passing SVI slice; never extend either tail. Cap added
grid points at 2,000 and report failure if exceeded. Report filled counts
and the difference from the observed-only estimate. Compare each series
with same-date VIX using correlation, RMSE and mean gap in vol points.

## D. Variance risk premium and diagnostic payoff

Primary VRP_t = (VIX_t/100)**2 - 252*mean(RV[t+1:t+21]), requiring all 21
future sessions. RV is intraday-only; this differs from a full-day variance
swap payoff and is labelled accordingly. Report a separate sensitivity
that adds observed overnight squared returns, requiring complete inputs.
Use the observed-only SPY implied-variance series as a 2019-2021 check.
Keep the end-of-sample forward window missing.
This realized ex-post spread is not an origin-observable estimate of the
difference between risk-neutral and physical conditional expectations.

For the short-variance diagnostic, select the first available origin of each
calendar month that does not overlap the prior 21-session holding interval.
Notional is one, with no leverage, reinvestment or transaction-cost claim.
At settlement, cash change = (21/252)*VRP_at_origin. Equity starts at one;
report cumulative cash change and maximum cash-equity drawdown, including
the 2020 window. This is not marked-to-market tradable performance, and the
VIX/SPY underlier, maturity and overnight mismatches must remain visible.

## E. Forecast models and inference

Fit direct, level-RV regressions separately at each horizon. Include an
intercept and RV at t, its last-five-session mean, and its last-22-session
mean. HAR-RV uses these alone. HARQ adds RV_t*sqrt(RQ_t), the daily-lag
interaction, not full HARQ-F. This uncentered parameterization spans the
same regressors as centering sqrt(RQ) within training; there is no full-sample
normalization. HAR+VIX adds (VIX_t/100)**2 / 252. Fit by least squares with
training-only column scaling for numerical conditioning. No regularization
search, log specification or fitted-value winsorization. Floor forecasts at
1e-12 daily variance and report the number floored.

GARCH(1,1) uses the existing Gaussian constant-mean model on daily
close-to-close returns. The first forecast is omega + alpha*last_residual**2
+ beta*last_variance; later forecasts use the standard persistence recursion.
Average the h forecast daily variances without multiplying by 252. Report
optimizer failures and exclude unsuccessful fits, rather than treating an
initial-value fallback as fitted parameters. Missing returns break the
recursion: use the most recent contiguous available history, and report its
length. Its overnight-inclusive return input differs from the primary RV
target, an explicit baseline limitation.

Primary four-model comparisons use common forecast origins and targets for
HAR-RV, HARQ, HAR+VIX and GARCH. A separate earlier three-model comparison
omits HAR+VIX. Report individual-model availability but never compare losses
computed on different dates as a common-sample ranking. As a predeclared
secondary check for the surface part of the question, fit HAR+SPY-IV30 on
the observed-only surface variance/252 and compare it with HAR-RV and
HAR+VIX on their shared 2019-2021 origins, subject to the same training rule.
No result is required when the common sample is inadequate.

Losses are squared error and the existing QLIKE convention
log(forecast) + actual/forecast - 1, using daily-variance units. This QLIKE
differs from normalized QLIKE by a target-only term; pairwise differences
are unchanged on identical target dates. Require nonnegative finite actuals
and positive finite forecasts. Invalid values stay missing, not zero loss.

Pairwise Diebold-Mariano statistics use loss_A - loss_B, a Bartlett
Newey-West long-run variance with lag h, and asymptotic two-sided normal
p-values. Positive statistics indicate larger loss for A. Preserve session
positions when computing lag products over missing origins. Require at least
max(30, 2*h+1) paired origins. Zero long-run variance produces an unavailable
test except for exactly equal loss sequences (statistic 0, p-value 1).
Report Holm-adjusted p-values within each horizon/loss/comparison group.
Nested-model comparisons and finite-sample inference remain limitations.

The 10% Model Confidence Set uses `arch.bootstrap.MCS`, method R,
1,000 stationary-bootstrap replications, seed 1729, and mean block length
max(h, ceil(sqrt(n))). Use the longest contiguous common-sample segment
(earliest on ties), requiring at least max(60, 2*h+1) origins; report how
many otherwise common origins were excluded by this requirement. Duplicate
loss columns are grouped and their membership/p-values mapped back. Report
unavailable status for degenerate unequal-loss comparisons or failures.

## F. Roughness and a pricing prototype

Use log_sigma = 0.5*log(RV), without annualization, and moments
mean(abs(log_sigma[t+Delta]-log_sigma[t])**q) for
q in {0.5,1,1.5,2,3} and Delta in {1,...,50} XNYS sessions. Preserve gaps and
require at least 100 finite endpoint pairs per moment. Regress log moments
on log Delta with an intercept; H_q is slope/q. Require all 50 lag moments
for a reported H_q. Report coefficients, R-squared and pair counts.

Percentile 95% intervals use 1,000 circular-block resamples of length 100,
seed 1729. Resample the already-computed, jointly aligned increment-moment
vectors, not concatenated price-level blocks that create artificial jumps.
Report bootstrap failures and require at least 900 valid replications for
an interval. The q=2 estimate is the preselected pricing H, not the q yielding
the best smile fit. Do not clip H into the prototype's (0,0.5) domain.

The rough-Bergomi prototype prices one descriptive, in-sample smile: the
first eligible 2019 date, the passing expiry closest to 30 days (earlier on
ties, 7-90 DTE), and up to 11 evenly ranked strikes with abs(k)<=0.2. Require
at least seven strikes. Fix H to the empirical q=2 value and xi0 to that
smile's interpolated ATM IV squared. In forward units, evaluate eta in
{0.5,1,1.5,2} and rho in {-0.9,-0.7,-0.5,-0.3}, with 4,096 antithetic paths,
128 time steps and common seed 1701. Select minimum IV RMSE, then evaluate
that pair with 16,384 paths and independent seed 1702. Report both RMSEs and
simulation error. This is not a held-out model selection or trading result.

## Execution, acceptance and amendments

### 2026-09-25: operational clarification for study D

Before computing study D, fix the following implementation details. These
clarify information sets and missing-settlement reporting, not the payoff
formula, quote filters or sample bounds.

- An available entry needs a finite nonnegative implied annual variance
  known at that origin. Select entries without consulting current or future
  RV, future implied variance or eventual settlement availability. An entry
  at the previous settlement's end-of-session timestamp is allowed: its
  first realized-variance observation is the following session. Reserve the
  full 21-session interval even when the eventual settlement is missing.
  Use the same entry schedule for both realized-variance definitions.
- Study origins end on 2021-05-06, including origins with incomplete future
  windows. Keep their scheduled settlement dates beyond the sample end.
  Missing future observations inside the sample and right-censored
  settlements are separate statuses. No replacement entry is selected.
- Recompute overnight squared log returns from each session's open and
  the preceding XNYS session's close, requiring both positive observed
  prices. Do not bridge missing sessions using the data layer's calendar-
  day gap heuristic. The overnight sensitivity adds this quantity to RV;
  it is not squared close-to-close returns.
- Cash changes occur only on scheduled settlement dates. A missing payment
  already due makes the cumulative equity path unavailable from that date;
  never skip it or treat it as zero. A payment not yet due does not alter
  cash before sample end and remains explicitly outstanding.
- Report full-sample and calendar-year VRP counts, mean, median, sample
  standard deviation, 5th/95th percentiles and positive fraction in annual
  variance units. Report the SPY/VIX check on paired origins as well as
  individual availability. For cash diagnostics, report sums and maximum
  drawdowns in equity units and fractions of the running cash-equity peak.
  Calendar-year cash windows, including 2020, rebase equity to one and use
  settlements falling within that year, without reselecting entries. Each
  window retains missing-payment and outstanding-position counts; its cash
  sum and drawdown are unavailable if any payment due in it is missing.

Large outputs and per-date checkpoints belong in `P3_CACHE_DIR`. Numerical
libraries use one thread. The full runner records input fingerprints,
configuration, dependency versions, seeds, runtime, statuses and sample
counts. Published names are `surfaces_summary.csv`, `pca.csv`,
`implied_var_vs_vix.csv`, `vrp.csv`, `horserace.csv`, `roughness.csv`, and
figures under `results/published/figures/`. Do not overwrite the Phase 3
quality reports with research output. A smoke run is not the full study.

Offline tests must cover flat-vol strip replication, irregular-strike
spacing, tenor bracketing, known-input HAC/DM, HARQ features, label maturity,
future-value perturbations, missing-session alignment, VRP settlement,
bootstrap determinism, and synthetic fractional-Brownian roughness recovery.
Use declared numerical tolerances; do not change them in response to real
research outcomes. Interpretation remains for the later write-up.

### 2026-10-01: exogenous discount factor and a one-parameter forward

Study A's parity rule above estimates the discount factor and the forward
jointly from the slope and intercept of C-P against K, and rejects the fit
unless 0.9 < DF <= 1.001. SPY options are American. The early-exercise
premium on the in-the-money leg grows with the strike, which steepens the
fitted slope and biases the estimated discount factor upward. The bound then
rejects the result. This is a design error, not an implementation one, and it
is measured rather than asserted.

| Quantity | Before | After |
| --- | --- | --- |
| Discount factor | fitted slope of C-P on K | `exp(-r(T)*T)` from a FRED Treasury curve |
| Free parameters per expiry | 2 (DF and F) | 1 (F) |
| Forward estimator | least squares over +/-10% of spot | `F = K* + (C-P)/DF` at `argmin abs(C-P)` |
| Acceptance | `0.9 < DF <= 1.001` and `abs(log(F/S)) < 0.1` | per-strike forward spread <= 0.5% of spot and `abs(log(F/S)) < 0.1` |
| Previous-day fallback trigger | `insufficient_pairs` only | any unsuccessful status |
| 2019 in-scope expiries accepted | 2,273 of 7,499 | 7,499 of 7,499 |
| 2019 accepted slices, 91-180 DTE | 0 | 795 |

Take the discount factor from DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2 and DGS5,
converted to continuously compounded rates as `2*log(1 + y/2)`, interpolated
linearly in maturity on that rate and held flat outside the pillars. A date
without an observation reuses the most recent earlier curve for at most four
calendar days and is never interpolated from a later date. Treating a par
yield as a zero rate is an accepted approximation of a few basis points.

Estimate the forward alone, by the Cboe VIX rule already cited below:
`F = K* + (C-P)/DF` at the strike minimizing `abs(C-P)`, where the
early-exercise premium is smallest. Report the mean of `K + (C-P)/DF` over
the five paired strikes nearest `K*` as a cross-check, and use the largest
deviation among those per-strike estimates as the acceptance test, since one
free parameter cannot absorb a slope bias.

Do not filter on the implied dividend yield `q = r - log(F/S)/T`. At short
maturity the `1/T` factor turns the gap between the option snapshot time and
the spot reference time into tens of percent of implied yield: on 2019-01-09
the estimate runs 0.31% at 7-30 DTE against 1.73% beyond a year, with the
forward itself unaffected because it never uses the spot. Publish `q` as a
diagnostic and validate on maturities beyond six months only. Also publish
the two-parameter discount factor beside the curve value so the
early-exercise bias stays a reported quantity.

### 2026-10-01: bounded missing-session tolerance in lag averages and the confidence set

Section E above requires full rolling windows and the longest contiguous
common segment for the Model Confidence Set. One source session,
2013-12-23, carries 352 of 390 minute bars and is not a recognized half day,
so its realized variance is missing. Under the original rules that single
day voided 22 consecutive origins of weekly and monthly predictors and split
the confidence-set sample, which then began at 2014-01-27 and discarded 2010
to 2013 entirely.

| Quantity | Before | After |
| --- | --- | --- |
| Weekly lag average | 5 of 5 sessions required | 4 of 5 required |
| Monthly lag average | 22 of 22 sessions required | 20 of 22 required |
| Confidence-set sample | longest contiguous common segment | every common origin |
| First MCS origin, h=1 | 2014-01-27 | the panel start |
| MCS origins used, h=1 | 1,832 of 2,579 common | every common origin |

Neither change uses future information. Keep the strict target rule: a
horizon-h label still requires every session in its window, because that is
the quantity under study. Continue to compute and publish the contiguous
segment result as the strict-assumption sensitivity, since a stationary
bootstrap assumes contiguity; the default accepts mispairing across the few
remaining gaps rather than deleting a market regime.

### 2026-10-01: insanity filter as a secondary forecast specification

Section E fixes a 1e-12 daily-variance floor and forbids fitted-value
winsorization. Unconstrained HARQ and HAR+VIX regressions fit a negative
variance at some origins, so the floored forecast sits about eight orders of
magnitude below the actual and contributes roughly 1e8 to QLIKE. Fifteen
origins at h=1 then determine mean QLIKE, the significant QLIKE comparisons
and the h=1 confidence set. The counts were reported; the inference was not
usable.

| Quantity | Primary, unchanged | Secondary, added |
| --- | --- | --- |
| Out-of-range forecast | floored at 1e-12 | replaced by the training-sample label mean |
| Range test | none | training-sample label minimum and maximum |
| Reported in | every loss, DM test and MCS | every loss, DM test and MCS |

Bollerslev, Patton and Quaedvlieg (2016), already cited below for HARQ, use
an insanity filter for this. Add it as a clearly labelled secondary
specification: a forecast outside the range of the labels its own fit
trained on is replaced by that training sample's mean. It uses no label
beyond its origin, and GARCH cannot fit a negative variance so its two
columns agree by construction. The preregistered floored specification
remains primary and every table carries both under a `forecast_variant`
column.

## Method references

- [Cboe VIX methodology](https://cdn.cboe.com/resources/vix/VIX_Methodology.pdf):
  discrete option-strip variance and maturity weighting; adapted as above.
- [Bollerslev, Tauchen and Zhou (2009)](https://public.econ.duke.edu/~get/wpapers/btz.pdf):
  implied/realized variance and variance-risk-premium motivation; the
  ex-post payoff diagnostic here is not their return-predictability test.
- [Bollerslev, Patton and Quaedvlieg (2016)](https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_JoE_2016.pdf):
  HARQ daily quarticity interaction.
- [MCS implementation and Hansen, Lunde and Nason reference](https://bashtage.github.io/arch/multiple-comparison/generated/arch.bootstrap.MCS.html).
- [Gatheral, Jaisson and Rosenbaum](https://arxiv.org/abs/1410.3394):
  log-volatility increment-moment scaling.
- [Exchange calendar implementation](https://github.com/gerrymanoim/exchange_calendars).
