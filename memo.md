# SPY Volatility Surface Dynamics: Research Memo

Paritosh Dwivedi

## Abstract

This note records six historical studies under the [committed research design](docs/preregistration.md): price-derived SVI/SSVI surfaces, consecutive-session implied-volatility PCA, 30-day option-strip variance, ex-post implied-minus-realized variance, expanding-window RV forecasts, and roughness with one descriptive pricing exercise. The surface window requests 2019–2024; realized-variance inputs end on 2021-05-06. Missing inputs, unsuccessful fits and inadequate inference samples remain explicit rather than being filled or replaced.

The complete surface panel has 1,359 dates and 1,261 consecutive-session changes. Its first three IV-change PCA shares are 90.7904%, 5.3365% and 2.2328%. Observed-only SPY strip variance is available on 1,358 dates and correlates 0.997972 with VIX at 0.645259 vol points RMSE. The primary VIX-minus-future-intraday-RV spread averages 0.021567 in annual variance units over 2,813 origins, and 0.008365 once overnight variance enters the realized measure. Four-model forecast comparisons have 2,600, 2,588 and 2,516 common origins at horizons 1, 5 and 22. The preselected roughness estimate is H(q=2)=0.177007, with percentile interval [0.137567, 0.216999]. Tables below report the accompanying coverage, loss tests and limitations.

Three dated amendments changed the design after it was committed, all before the affected results were recomputed. The largest replaced a jointly fitted discount factor with an exogenous Treasury curve, because put-call parity cannot identify a discount factor from American options; that single choice determines how much of the requested panel exists at all, and the earlier specification had discarded roughly two thirds of it.

Read together, the studies give a narrow answer to the question. SPY's implied-volatility surface moves almost entirely in parallel: one level factor explains 90.8% of daily IV changes, and that share rises rather than falls in stressed samples. Implied volatility does carry information about future realized volatility beyond HAR-type models, but unevenly: adding VIX lowers squared-error loss at every horizon and most at 22 sessions, where the 30-day implied tenor matches the target window, while the surface's own 30-day strip adds nothing over a 16-month overlap. The apparent variance risk premium in this sample is also mostly a measurement artifact: it is 0.0216 against intraday realized variance and 0.0084 against intraday-plus-overnight, so roughly three fifths of it is the variance that the 6.5-hour realized measure never sees. Volatility is rough, with H near 0.18 and stable across moment orders.

## 1. Question and scope

What drives SPY's implied-volatility surface, and does implied volatility forecast realized volatility beyond HAR-type models? Surface representation and forecast evaluation are separate parts of the question. The PCA describes observed fitted-surface changes; it is not a forecast model. The forecast exercise compares RV-based regressions with an added VIX predictor and a Gaussian GARCH baseline. A predeclared observed-SPY-implied-variance extension is now estimable and reported, on a sample too short to settle its question.

The design was committed before these revised studies ran. Data-quality diagnostics were already known, so pre-registration does not imply that the raw data were previously unseen. Four dated amendments are in force: an operational clarification for the settlement diagnostic, the exogenous discount curve, a bounded missing-session tolerance in lag averages and the confidence set, and an insanity filter reported as a secondary forecast rule. No result-dependent relaxation of quote filters or training minimums was made, and the preregistered forecast floor remains the primary specification.

## 2. Data, clocks and information sets

The surface source is the local 2019–2024 version of Kaggle's “S&P 500 Options (SPY) Implied Volatility 2019–24.” Kaggle's “SPY Daily EOD Options Quotes 2020–2022” (optionsDX) is a source check, not a replacement panel selected by fit performance. Kaggle's “SPY 1-minute data” supplies 2008-01-22–2021-05-06 intraday observations; FRED supplies VIXCLS and the constant-maturity Treasury yields DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2 and DGS5 over 2010-01-04–2026-04-24. Dataset links and the bibliography are in the [README](README.md#data-and-coverage). Raw market files are local, read-only inputs and are not distributed with this repository.

Annual JSON chains are parsed one day at a time. The data layer retains vendor fields and quote failures, checks duplicates, compares matched source prices and IVs, and records the source of the spot reference. A short-expiry parity proxy is explicitly not an observed underlying close and is never used to create returns. optionsDX references can also be inputs to the main source's spot construction, limiting independence of the cross-source comparison. On 249, 252 and 247 overlapping 2020–2022 sessions, median absolute mid differences are 0.095, 0.060 and 0.095 and median absolute IV differences are 0.066, 0.041 and 0.063 vol points. [Quality report](results/published/data_quality.json) and [source comparison](results/published/source_crosscheck.csv) provide the retained diagnostics.

Minute timestamps are interpreted as bar starts after testing candidate time zones against regular-session completeness; the source is a Mountain-time export, and only that hypothesis yields 390 bars on 3,320 of 3,347 sessions. Five-minute returns use the 09:30 open followed by closes of 09:34, 09:39, …, 15:59 bars. A full session contains 78 returns; a complete half-day candidate contains 42 and is not scaled to a full day. Every five-minute interval needs all constituent closes. Conflicting repeated timestamps invalidate that timestamp. Primary RV is the sum of squared intraday returns; RQ is `n/3 * sum(r⁴)`. Incomplete sessions remain missing for research. Overnight squared returns are a separate sensitivity, recomputed using adjacent XNYS sessions.

Daily inputs are reindexed to an explicit XNYS calendar. An origin is the end of session t after historical end-of-day predictors are available. A horizon-h label is the mean RV over t+1,…,t+h; only labels whose last session has occurred by t may enter estimation, and the label window itself admits no missing session. Lag averages tolerate one missing session of five and two of 22, so one incomplete source day costs one observation rather than 22. The input archive does not preserve release timestamps or revisions, so this is not a point-in-time executable closing-auction study.

The options window contains 1,510 requested sessions and 1,508 source-present dates. 1,359 produce converged SSVI surfaces and complete research grids; 149 have no filtered quotes at all, every one of them a 2023 or 2024 session with no usable spot reference. The roughness calendar contains 3,347 sessions, with 3,343 complete RV observations. The tracked `SYN` option fixture is labelled synthetic and is used only by offline tests; it contributes no empirical result here.

## 3. Surface construction and numerical diagnostics

### Discount factors and forwards

Expiry-specific put-call parity cannot identify both the discount factor and the forward from American quotes. Regressing `C-P` on `K` gives the discount factor as minus the slope, but the early-exercise premium on the in-the-money leg grows with the strike, steepens that slope, and biases the estimate upward. On 2019 chains the two-parameter estimate exceeds one for every expiry under roughly 200 DTE, by a median 128 basis points; the median bias is 327 basis points in 2023 and 414 in 2024, and 52% to 91% of expiries per year exceed one. Under the original validity bound `0.9 < DF <= 1.001` those fits were rejected, which in 2019 alone discarded 5,226 of 7,499 in-scope expiries, each with at least five paired strikes and a median of 51.

The discount factor now comes from the Treasury curve: yields converted as `2*log(1 + y/2)`, interpolated linearly in maturity, held flat outside the pillars, and reused for at most four calendar days when a date has no observation. Only the forward is fitted, by the Cboe rule `F = K* + (C-P)/DF` at the strike minimizing `abs(C-P)`, where the early-exercise premium is smallest. Acceptance is a self-consistency test: the largest deviation among per-strike `K + (C-P)/DF` estimates over the five strikes nearest `K*` must be at most 0.5% of spot, with `abs(log(F/S)) < 0.1`. Across six years, 39,628 of 39,653 in-scope expiries fit directly, 21 reuse the previous day's carry, and 4 fail.

The implied dividend yield `q = r - log(F/S)/T` is published as a diagnostic and never filtered on. Its long-maturity median runs 1.73%, 1.30%, 0.95%, 1.32%, 1.71% and 1.27% for 2019 through 2024, which is the independent check that matters: nothing in the estimator targets a dividend yield, and these are SPY's. Short maturities carry no information about `q`, because the `1/T` factor amplifies the gap between the option snapshot time and the spot reference time; on 2019-01-09 the term structure of implied `q` runs 0.31% at 7–30 DTE to 1.73% beyond a year. The forward itself is unaffected, since it never uses the spot. The two-parameter discount factor is retained per expiry so the bias remains a measured quantity rather than a claim.

### Calibration and arbitrage diagnostics

Calibration uses puts below F and calls at or above F. Black-76 IV is solved from bid/ask mids with strict price bounds; vendor IV is not substituted. Positive bids, noncrossed prices, relative spread ≤0.5, vega ≥1e-6 and 7–730 DTE are fixed restrictions. Maturity is ACT/365, k=log(K/F), and total variance is w=IV²T. SPY's American exercise feature and dividends remain limitations of this European-equivalent construction.

Raw SVI fits each eligible expiry with seven or more strikes using `w(k)=a+b*(rho*(k−m)+sqrt((k−m)²+sigma²))`. SSVI jointly fits a date with at least five usable expiries, monotone ATM total variance, and power-law phi. Both use the registered SLSQP settings and mean-one vega weights. Only converged finite-positive fits enter research; an initial-value fallback is not counted as a calibration.

| DTE bucket | Accepted SVI slices | SVI IV RMSE | SSVI IV RMSE |
| --- | ---: | ---: | ---: |
| 7–30 | 13,390 | 1.715114 | 4.138927 |
| 31–90 | 7,931 | 1.299900 | 3.487559 |
| 91–180 | 5,284 | 1.185364 | 2.654687 |
| 181–365 | 6,968 | 0.803130 | 1.610202 |
| 366–730 | 6,063 | 0.504404 | 0.896015 |

RMSE is unweighted IV error in vol points, aggregated over each model's scored quotes, not an assertion of identical model coverage. There are 39,649 SVI attempts, 39,636 accepted fits and 12 failures, on 4,455,636 scored quotes. Of the accepted slices, 625 fail butterfly checks, with 23,190 violations among 31,748,436 tested points. Analytic density diagnostics use at least 801 points over [-2,2], positive variance and wing constraints. Calendar checks report 7,479,062 SVI grid violations among 30,659,877 tested points and 655 ATM-theta violations among 38,277 pairs. Accepted SSVI slices have no butterfly, calendar or theta violations on the tested grid. [The complete surface table](results/published/surfaces_summary.csv) retains additional model and period denominators. A finite grid cannot establish global absence of arbitrage.

The two parameterizations fail in opposite directions, and the contrast is the useful result. Per-expiry SVI fits the quoted smiles 1.8 to 2.7 times more accurately than SSVI at every maturity bucket, but because each expiry is fitted independently nothing constrains total variance to increase with maturity, and 24.4% of tested calendar pairs violate it. SSVI imposes a surface and reports no violation anywhere, but one power-law `phi(theta)` has to span 7 to 730 days, and it misses short maturities by 4.14 vol points, 2.4 times SVI's error there. Neither object is the quoted surface: SVI is a locally faithful fit that is not a surface, and SSVI is a surface that is not locally faithful. Everything downstream inherits that choice. The strip in section 5 uses observed quotes with SVI only to fill interior gaps, so it is close to the data; the PCA in section 4 reads coordinates off SSVI, so it describes a smoothed object whose short-maturity wing carries several vol points of parameterization error. The honest reading of the PCA shares below is that they characterize a deliberately smooth representation of the surface, not the raw quotes.

## 4. Surface PCA

The registered surface vector consists of 55 SSVI IV coordinates: eleven log-moneyness values from −0.30 to 0.20 at spacing 0.05, across 30, 60, 90, 180 and 365 days. The monotone ATM curve is interpolated only within fitted maturities. Strikes outside observed support are flagged; their mean fraction in complete grids is 10.7071%. Complete vectors are differenced only between consecutive XNYS sessions, then centered without coordinate standardization.

| Requested sample | Complete grids | Consecutive changes | PC1 | PC2 | PC3 | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1,359 | 1,261 | 90.7904% | 5.3365% | 2.2328% | 1.6403% |
| 2019–2021 | 755 | 752 | 90.8555% | 5.4992% | 2.2117% | 1.4335% |
| 2022–2024 | 604 | 508 | 92.8233% | 3.2115% | 2.0338% | 1.9313% |
| Feb–Apr 2020 | 62 | 61 | 93.3340% | 4.0160% | 1.8093% | 0.8408% |

The full changes run from 2019-01-03 to 2024-12-27, so every requested period is populated across its own span. Missing surfaces are not bridged. Component signs put the largest-absolute loading positive. [All loadings, absolute correlations and principal angles](results/published/pca.csv) are reported without assigning level/slope/curvature names.

A single component explains 90.8% of daily IV-change variance across 55 coordinates, and its loadings are positive and nearly uniform in both moneyness and tenor. SPY's implied-volatility surface, as represented here, essentially moves up and down as one object; the next two components together account for 7.6%, and 1.6% is left to the remaining 52 directions. That is a slightly lower level share than Cont and da Fonseca report for SPX IV changes, which is the expected direction given that this surface is an SSVI fit to a 55-point grid with 10.7% of strike coordinates extrapolated, so some genuine wing variation is smoothed away before the PCA sees it.

The sub-period pattern is the more interesting part. If the level factor were an artifact of quiet markets one would expect it to weaken under stress, and it does the opposite: PC1 rises to 93.3% over February to April 2020 and to 92.8% over 2022–2024, while PC2 falls from 5.5% to 3.2%. In this sample the surface becomes more, not less, parallel when volatility moves violently. Skew and term-structure dynamics are therefore second-order relative to level even during a crash, which is a constraint on any model that earns its structure from skew dynamics. Two caveats bound the claim: the comparison periods differ in length and in grid coverage (604 of 753 sessions in 2022–2024 against 755 of 757 in 2019–2021), and these are changes in a fitted surface, so a parameterization that smooths wings will mechanically favour a level factor.

## 5. Implied versus realized variance

### Thirty-day option-strip variance

A Cboe-style discrete OTM strip uses parity F and the curve DF, strike-spacing weights, and the K0 correction. At least seven strikes, including two on each side of K0, are required. K0 uses the average valid call and put mids. The nearest eligible expiries bracket 30 days within 7–60 DTE; interpolation is in total variance. Missing brackets, invalid strips and negative integrals remain unavailable. Neither maturity nor strike tails are extrapolated.

The observed-only variant is available on 1,358 dates and the interior-SVI-filled variant on 1,357. Interior filling preserves observed quotes and inserts only absent strikes between observed endpoints using a converged, butterfly-passing SVI slice; it adds 187,377 points in total and at most 474 on one date, and moves the strip by 0.023961 vol points on average. The two variants share 1,357 paired dates with the same maturity brackets on 1,332. Observed coverage is 251, 252, 251, 251, 195 and 158 dates in 2019 through 2024. Of 21,312 expiry-level attempts, 19,494 succeed, 1,791 lack a forward, 22 fail the K0 pair requirement and 5 give an invalid strip.

| Variant | Available dates | VIX correlation | VIX RMSE, vol points | Mean gap, vol points |
| --- | ---: | ---: | ---: | ---: |
| Observed | 1,358 | 0.997972 | 0.645259 | −0.334740 |
| Interior SVI filled | 1,357 | 0.997831 | 0.633661 | −0.311255 |

The [comparison table](results/published/implied_var_vs_vix.csv) reports finite-strike support, filling counts and failure statuses. Correlations use each variant's same-date VIX intersection. SPY options, finite tails, quality filters and American exercise prevent this approximation from being an exact SPX VIX reconstruction.

This is the cleanest validation in the project, and it validates the forward construction rather than the strip alone. A 30-day variance strip built independently from SPY OTM quotes tracks the published SPX VIX at 0.997972 correlation and 0.645 vol points RMSE, with a mean gap of −0.335 vol points. Both the sign and the size of that gap are what the construction predicts: finite strike support truncates the tails and so understates variance, and SPY is a slightly less volatile underlying than SPX at the same tenor. Nothing in the strip is fitted to VIX, so the agreement is a joint test of the forward, the discount factor, the IV inversion and the quadrature. It is also what broke before: under the earlier forwards this comparison existed on 395 dates with 1.208 vol points RMSE, and almost every gain here came from fixing the discount factor rather than from changing the strip.

### Ex-post spreads and settlement cash

The primary spread is `(VIX/100)² − 252*mean(RV[t+1:t+21])`. It needs all 21 future sessions. The overnight sensitivity adds squared open-to-previous-close returns on adjacent XNYS sessions. This realized ex-post quantity is not an estimate available at the origin of the conditional risk-neutral-minus-physical expectation.

| Source and sample | RV definition | n | Mean annual VRP | Positive fraction |
| --- | --- | ---: | ---: | ---: |
| VIX, individual | Intraday | 2,813 | 0.021567 | 93.8500% |
| VIX, individual | Intraday + overnight | 2,813 | 0.008365 | 87.4156% |
| VIX, paired | Intraday | 568 | 0.030953 | 93.6620% |
| SPY observed, paired | Intraday | 568 | 0.028783 | 92.9577% |
| VIX, paired | Intraday + overnight | 568 | −0.001316 | 84.3310% |
| SPY observed, paired | Intraday + overnight | 568 | −0.003485 | 83.6268% |

Among 2,855 VIX origins, 2,813 have valid targets, 21 lack future RV inside the sample and 21 are right-censored. The SPY-era origins yield 568 valid targets, 2 missing implied values and 21 right-censored targets. SPY/VIX comparisons use the paired sample, not unequal individual histories.

The unit-notional short-variance diagnostic chooses the first available monthly origin with no overlapping 21-session holding interval, without consulting future RV. Cash moves only at settlement, by `(21/252)*VRP`; equity starts at one. There are no leverage, reinvestment, transaction-cost or marked-to-market assumptions. VIX has 136 entries and 135 settlements due: 134 known, one missing; one additional position is outstanding. The missing payment due 2014-01-07 follows one incomplete minute session, 2013-12-23, whose realized variance is unavailable; the strict 21-session target window takes no lag tolerance, so full-period cumulative cash and drawdown remain unavailable from that date rather than being skipped or set to zero. In the separately rebased 2020 window, VIX intraday cash change is +0.028568 with maximum cash drawdown 0.012317; with overnight RV they are −0.036481 and 0.061239. The observed-SPY entries now total 29 with 28 known payments and one outstanding, summing to +0.058345 intraday and −0.015012 with overnight RV. [Distribution and cash outputs](results/published/vrp.csv) include yearly counts and missing-payment statuses.

The variance premium in this sample is mostly a clock artifact, and that is the main thing these rows establish. Against intraday realized variance the mean VIX spread is 0.021567 and positive on 93.9% of origins, which reads as a large and reliable premium. Adding the overnight squared return to the same realized measure, on the same origins, cuts the mean to 0.008365 and the positive fraction to 87.4%. Roughly three fifths of the apparent premium is simply the variance that a 09:30-to-16:00 realized measure never observes, and the comparison is not even like for like: VIX prices 24-hour variance over 30 calendar days while intraday RV measures 6.5 hours over 21 sessions. A residual premium does survive, and its sign and rough size are consistent with Bollerslev, Tauchen and Zhou, but any claim resting on the intraday figure alone is overstating it by a factor of about two and a half. The paired SPY-era rows make the point more sharply still: over 2019-01 to 2021-04 the full-day measure turns both implied sources slightly negative, which is what a window containing the 2020 crash should do to an ex-post spread. The settlement-cash columns carry the same warning in equity units, where the 2020 window changes sign between the two realized measures.

## 6. Forecasting and inference

Expanding direct regressions include an intercept, RV at t and trailing five- and 22-session RV means, with lag averages requiring four of five and 20 of 22 sessions. HARQ adds the daily interaction `RV_t*sqrt(RQ_t)`, not a full HARQ-F specification. HAR+VIX adds VIX annual variance divided by 252. Training-only column scaling conditions ordinary least squares without regularization. Each fit requires 252 complete matured labels. The target is mean future daily RV, not an annualized quantity.

Two forecast rules are reported throughout. The preregistered primary rule floors any forecast below 1e-12 daily variance. The secondary rule, added by amendment, applies the Bollerslev, Patton and Quaedvlieg insanity filter: a forecast outside the range of its own training labels is replaced by that sample's mean. HARQ floors 19 forecasts at h=1 and HAR+VIX floors 10 at h=1 and 6 at h=5; the filter replaces 84 and 34 respectively.

Gaussian constant-mean GARCH(1,1) fits close-to-close log returns, using the most recent contiguous return history and at least 252 returns. Horizon forecasts average daily variances without annualization. All 2,855 origin fits succeed. Close-to-close inputs contain overnight variation, whereas the primary target is intraday-only.

| h | Common n | Model | MSE | QLIKE (floored) | QLIKE (filtered) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 2,600 | HAR-RV | 1.408315e-08 | −10.17067 | −10.17067 |
| 1 | 2,600 | HARQ | 1.354843e-08 | 35581.40 | −10.05970 |
| 1 | 2,600 | HAR+VIX | 1.313892e-08 | 175945.6 | −10.10337 |
| 1 | 2,600 | GARCH | 4.624865e-08 | −9.985140 | −9.985140 |
| 5 | 2,588 | HAR-RV | 1.254759e-08 | −10.05390 | −10.05390 |
| 5 | 2,588 | HARQ | 1.187508e-08 | −10.09256 | −10.09256 |
| 5 | 2,588 | HAR+VIX | 1.216894e-08 | 579772.5 | −10.06773 |
| 5 | 2,588 | GARCH | 4.809347e-08 | −9.899452 | −9.899452 |
| 22 | 2,537 | HAR-RV | 1.711532e-08 | −9.801349 | −9.801349 |
| 22 | 2,537 | HARQ | 1.663365e-08 | −9.818036 | −9.818036 |
| 22 | 2,537 | HAR+VIX | 1.392505e-08 | −9.822642 | −9.810000 |
| 22 | 2,537 | GARCH | 6.319517e-08 | −9.702123 | −9.702123 |

QLIKE is `log(forecast)+actual/forecast−1`. Its target-only difference from normalized QLIKE cancels in common-date pairwise comparisons. The earlier three-model comparison excludes HAR+VIX and has 2,852, 2,844 and 2,810 common origins; it is a separate sample. DM uses loss(HAR-RV) minus loss(comparator), Bartlett HAC lag h preserving session positions, and two-sided normal p-values. Positive statistics mean larger HAR-RV loss. Holm adjustment includes every pair within the relevant horizon, loss and group.

| h | Loss | Variant | HARQ: DM / Holm p | HAR+VIX: DM / Holm p | GARCH: DM / Holm p |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | MSE | floored | 1.0369 / 0.5995 | 1.3069 / 0.5738 | −2.8958 / 0.01923 |
| 1 | QLIKE | floored | −3.5234 / 0.002132 | −2.1275 / 0.1001 | −18.398 / 1.4e-74 |
| 1 | QLIKE | filtered | −6.6288 / 1.3e-10 | −4.3090 / 5.1e-05 | −18.398 / 1.4e-74 |
| 5 | QLIKE | filtered | 6.6289 / 1.4e-10 | 0.7159 / 0.4741 | −10.479 / 3.2e-25 |
| 22 | QLIKE | filtered | 2.2492 / 0.1470 | 0.3782 / 1.0000 | −1.6545 / 0.3921 |

The 10% MCS uses method R, 1,000 stationary-bootstrap replications, seed 1729, and mean block length max(h,ceil(sqrt(n))). It now runs on every common origin; the longest-contiguous-segment version is retained as the strict-assumption sensitivity, and both are published.

| h | Sample | n | Excluded | First origin | MSE included | QLIKE included |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 1 | Common origins | 2,600 | 0 | 2011-01-03 | All four | HAR-RV |
| 5 | Common origins | 2,588 | 0 | 2011-01-07 | All four | HARQ, HAR+VIX |
| 22 | Common origins | 2,537 | 0 | 2011-02-02 | All four | GARCH, HAR+VIX, HARQ |
| 1 | Contiguous segment | 1,853 | 747 | 2013-12-24 | All four | HAR-RV |
| 5 | Contiguous segment | 1,849 | 739 | 2013-12-24 | All four | HAR+VIX, HARQ |
| 22 | Contiguous segment | 1,832 | 705 | 2013-12-24 | All four | All four |

The observed-SPY secondary regression now reaches 588 training labels and supplies 337, 333 and 316 forecasts from 2020-01-03 to 2021-05-06. On its 336, 328 and 294 common origins it does not improve on HAR-RV: filtered MSE 1.0116e-07 against 7.3882e-08 at h=1, and filtered QLIKE −9.1171 against −9.3595. It stays inside the 10% MSE confidence set at h=1 with p=0.148. The [published forecast table](results/published/horserace.csv) retains every pairwise statistic, segment date, MCS p-value and availability count. These tests use nested regression specifications, overlapping targets and finite samples; p-values are reported without a universal model-superiority claim.

Implied volatility does add to HAR-type models, and the horizon at which it adds is informative. Adding VIX lowers mean squared error at all three horizons, by 6.7% at h=1, 3.0% at h=5 and 18.6% at h=22. The gain is largest where the predictor's own tenor matches the target window: VIX prices 30 calendar days, which is close to 22 sessions and far from one. Under QLIKE the ordering reverses at the short horizon, where HAR-RV is alone in the confidence set and significantly beats both HARQ and HAR+VIX, while at 22 sessions the set widens to three models and HAR-RV is not among the survivors on the filtered rule. That divergence is not a contradiction: QLIKE penalizes proportional error and so weights quiet days that MSE barely notices, and a VIX-augmented forecast is biased upward on quiet days by exactly the premium documented in section 5. The two losses are answering different questions, and reporting one alone would have produced a cleaner but less honest story. GARCH is dominated throughout by a factor of three to four in MSE and is excluded from every QLIKE set but one, which is the expected cost of a daily-return model against intraday realized variance.

Two cautions attach to the surface half of the answer. The 30-day SPY strip adds nothing over HAR-RV, but its 16-month overlap with the realized-variance sample begins in January 2020 and is dominated by one crash and recovery, so this is close to uninformative about its value in normal conditions; it is a sample limitation, not a finding about implied variance. And the floored-versus-filtered columns show how much the preregistered floor mattered: at h=1 the HAR+VIX comparison moves from p=0.100 to p=5.1e-05 purely by handling ten negative fitted variances in the standard way. Confidence-set membership is identical under both rules, so the qualitative conclusions survive; the significance levels do not, and the preregistered specification is reported as primary for that reason.

## 7. Roughness and a pricing prototype

Define log_sigma=0.5*log(RV). For moment orders q in {0.5,1,1.5,2,3} and session lags Delta=1,…,50, regress log mean absolute log_sigma increments to power q on log Delta; H is slope/q. Each moment needs at least 100 valid endpoint pairs, preserving gaps. All 50 lags are required. The observed pair counts range from 3,289 to 3,338. These inputs do not depend on the surface and are unchanged by the forward work.

| q | H | 95% percentile lower | Upper | R² |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.174334 | 0.145158 | 0.204776 | 0.993918 |
| 1 | 0.174791 | 0.143057 | 0.208344 | 0.995366 |
| 1.5 | 0.175663 | 0.140434 | 0.213353 | 0.995744 |
| 2 | 0.177007 | 0.137567 | 0.216999 | 0.995670 |
| 3 | 0.180557 | 0.130782 | 0.225109 | 0.994423 |

Intervals use 1,000 circular-block replications of length 100, seed 1729. Jointly aligned increment-moment vectors are resampled; concatenated price blocks that manufacture boundary jumps are not. All 1,000 replications are valid at each q. H(q=2) is preselected for pricing rather than chosen by smile fit; no clipping into the model domain occurs.

The descriptive rough-Bergomi exercise selects the first eligible 2019 date, 2019-01-02, and a passing expiry closest to 30 days, 2019-02-01 (30 DTE). Eleven evenly ranked strikes satisfy abs(log(K/F))≤0.2. Initial forward variance is the full filtered expiry's interpolated ATM IV², 0.042400, before strike subsampling. With H fixed, eta in {0.5,1,1.5,2} and rho in {−0.9,−0.7,−0.5,−0.3} form a 16-pair grid. Each uses 4,096 antithetic paths, 128 steps and common seed 1701.

Fourteen pairs produce finite scored smiles; eta=1.5 and eta=2 at rho=−0.9 have nonfinite smiles and stay unscored. Minimum grid IV RMSE selects eta=2, rho=−0.7 at 2.573556 vol points. Independent seed 1702 and 16,384 paths give RMSE 2.319992 vol points. The normalized terminal mean is 0.999672 with paired Monte Carlo standard error 0.000284. Price standard errors use antithetic-pair means; price intervals and Black-76 vega conversions produce reported IV uncertainty. [Full outputs](results/published/roughness.csv) include each strike and failed grid status.

The parameter selection is in-sample, with one smile and fixed time resolution. Monte Carlo uncertainty does not include discretization bias, market-data uncertainty or model error. Roughness scaling of observed RV is not identification of a unique physical volatility process.

The roughness estimate is the most robust number in this project and the pricing exercise the least. H sits between 0.174 and 0.181 across five moment orders with R² above 0.993 at each, and the near-constancy of H in q is itself the evidence for the monofractal scaling the estimator assumes: if log-volatility increments did not scale as a single power, H derived from q=0.5 and q=3 would separate, and they differ by 0.006 against bootstrap intervals 0.06 to 0.09 wide. The level is far below the 0.5 that any semimartingale volatility model implies and close to the 0.14 that Gatheral, Jaisson and Rosenbaum report for SPX, so the conclusion is the conventional one, reached on an independent SPY sample. The honest caveat runs the other way from the usual one: measurement error in RV biases such estimators downward, so 0.177 is if anything a lower bound on the true exponent, and the interval does not reflect that bias at all.

The pricing prototype should not be read as evidence about rough Bergomi. The selected eta=2 is the largest value on the registered grid and RMSE falls monotonically in eta at every rho, so the optimum lies outside the grid and the reported 2.32 vol points is an upper bound on the parameterization's misfit rather than its best fit. Combined with one smile, one date, in-sample selection, fixed H and 128 time steps, the exercise establishes only that the pipeline prices a real smile end to end with a roughness exponent estimated from separate data. A grid extended in eta would be the first thing to change.

## 8. Limitations and reproducibility

Coverage is now near-complete for the surface but not uniform. 149 sessions, all in 2023–2024, have no usable spot reference because the minute bars end 2021-05-06 and optionsDX ends 2022; they are excluded, not imputed. Missing sources, parity failures, nonconvergence and incomplete grids keep different statuses. Some retained grid strikes are model extrapolations, at 10.7% of coordinates on average. American exercise and dividends still affect the European-equivalent surface: the forward is estimated where the early-exercise premium is smallest, not removed, and nothing here de-Americanizes the quotes. Treasury par yields are treated as zero rates, worth a few basis points of curve error. Matching sources is not fully independent when they share spot references.

VIX is SPX-based while RV and options are SPY-based. Thirty calendar days and 21 trading sessions are not interchangeable. Intraday variance omits overnight movement; GARCH's close-to-close input includes it. Historical end-of-day alignment does not establish contemporaneous publication availability. Settlement-cash diagnostics have no marked-to-market pricing, transaction costs or investability assumptions. The confidence set now applies a stationary bootstrap across a small number of sample gaps rather than deleting the surrounding regime, which trades one approximation for another; both versions are published. No synthetic-panel forecast or old daily-return-proxy result is used as historical evidence.

The combined `make research` command runs studies sequentially with single-thread numerical libraries, validated daily and per-origin checkpoints, and stage logs. Checkpoint keys cover the option caches, the rate curve, settings, code hashes, dependency versions and seeds, so a changed data layer invalidates dependent research rather than being silently reused. A cold rebuild of the nine filtered option caches took 762 seconds and the combined research run 1,037 seconds. Six small numerical tables and four figures are published; raw data and detailed parquet files are not tracked. `make figures` regenerates figures solely from published tables. Exact setup and command names are in the [README](README.md#reproduce-and-verify).

Offline numerical and workflow tests pass on Python 3.11 and 3.12: 299 passed, two optional Torch checks skipped. Default tests neither access market files nor require network or the external data drive. The synthetic fixture is explicitly selected only in tests. A final clean-install check verifies packaging separately from the working environment.

## 9. Conclusion

The registered calculations and reporting artifacts are complete, with complete-sample, common-date, contiguous-segment and paired-implied results distinguished throughout. Two results remain explicitly unavailable: the VIX full cash path, after a missing settlement traceable to one incomplete minute session, and any global-arbitrage or trading-profitability conclusion, which this design cannot support.

On the question itself the evidence is consistent across the six studies. SPY's implied-volatility surface, as represented by an arbitrage-free SSVI fit, is dominated by a single near-uniform level factor that explains 90.8% of daily changes and becomes more dominant under stress, so what drives the surface is overwhelmingly the level of volatility rather than its shape. That level is priced coherently: an independently constructed 30-day SPY strip reproduces VIX to 0.645 vol points with the sign and size of gap that finite strikes and the SPY-SPX difference imply. Implied volatility forecasts realized volatility beyond HAR-type models under squared-error loss at every horizon, by 19% at 22 sessions where its tenor matches the target, but not under QLIKE at one session, where the variance premium biases it on quiet days. The premium itself is real but about two and a half times smaller than an intraday realized measure makes it look. Volatility is rough, with H near 0.18 on this sample and stable across moment orders.

The methodological result is the one worth carrying forward. Put-call parity cannot identify a discount factor from American options, and a sanity bound placed on an estimator with that bias will reject the data instead of the estimator: the earlier specification discarded two thirds of the panel, every short and medium maturity, and with them the PCA, the variance strip and the surface forecast test. Taking the discount factor from a rate curve and fitting only the forward recovered all of it, and the recovered panel then validated itself against an external series nobody fitted to. A diagnostic that cannot distinguish a bad estimator from bad data is the most expensive kind of silence.

## References

- Gatheral (2004), *A parsimonious arbitrage-free implied volatility parameterization*.
- Gatheral & Jacquier (2014), [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646).
- Cont & da Fonseca (2002), [Dynamics of implied volatility surfaces](https://rama.cont.perso.math.cnrs.fr/pdf/ImpliedVolDynamics.pdf).
- Demeterfi, Derman, Kamal & Zou (1999), [More than you ever wanted to know about volatility swaps](https://emanuelderman.com/wp-content/uploads/1999/02/gs-volatility_swaps.pdf).
- Bollerslev, Tauchen & Zhou (2009), [Expected stock returns and variance risk premia](https://public.econ.duke.edu/~get/wpapers/btz.pdf).
- Corsi (2009), [A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001).
- Bollerslev, Patton & Quaedvlieg (2016), [Exploiting the errors: A simple approach for improved volatility forecasting](https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_JoE_2016.pdf).
- Patton (2011), [Volatility forecast comparison using imperfect volatility proxies](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf).
- Hansen, Lunde & Nason (2011), [The Model Confidence Set](https://onlinelibrary.wiley.com/doi/abs/10.3982/ecta5771).
- Gatheral, Jaisson & Rosenbaum (2018), [Volatility is rough](https://arxiv.org/abs/1410.3394).
- Bayer, Friz & Gatheral (2016), *Pricing under rough volatility*; [author presentation](https://www.wias-berlin.de/people/bayerc/files/rough-vol.pdf).
- Cboe, [VIX methodology](https://cdn.cboe.com/resources/vix/VIX_Methodology.pdf).
- FRED, [constant-maturity Treasury yields](https://fred.stlouisfed.org/categories/115).
