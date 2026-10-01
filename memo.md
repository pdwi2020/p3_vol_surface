# SPY Volatility Surface Dynamics: Research Memo

Paritosh Dwivedi

## Abstract

This note records six historical studies under the [committed research design](docs/preregistration.md): price-derived SVI/SSVI surfaces, consecutive-session implied-volatility PCA, 30-day option-strip variance, ex-post implied-minus-realized variance, expanding-window RV forecasts, and roughness with one descriptive pricing exercise. The surface window requests 2019–2024; realized-variance inputs end on 2021-05-06. Missing inputs, unsuccessful fits and inadequate inference samples remain explicit rather than being filled or replaced.

The complete surface panel has 642 dates and 534 consecutive-session changes. Its first three IV-change PCA shares are 83.7132%, 7.2797% and 4.5929%. Observed-only SPY strip variance is available on 395 dates. The primary VIX-minus-future-intraday-RV spread averages 0.021567 in annual variance units over 2,813 origins. Four-model forecast comparisons have 2,579, 2,567 and 2,516 common origins at horizons 1, 5 and 22. The preselected roughness estimate is H(q=2)=0.177007, with percentile interval [0.137567, 0.216999]. Tables below report the accompanying coverage, loss tests and limitations.

TODO(Paritosh): interpretation

## 1. Question and scope

What drives SPY's implied-volatility surface, and does implied volatility forecast realized volatility beyond HAR-type models? Surface representation and forecast evaluation are separate parts of the question. The PCA describes observed fitted-surface changes; it is not a forecast model. The forecast exercise compares RV-based regressions with an added VIX predictor and a Gaussian GARCH baseline. A predeclared observed-SPY-implied-variance extension is retained even though its sample is inadequate.

The design was committed before these revised studies ran. Data-quality diagnostics were already known, so pre-registration does not imply that the raw data were previously unseen. A dated operational clarification fixes missing-payment handling in the variance-settlement diagnostic. No result-dependent relaxation of quote filters, training minimums or forecast floors was made.

## 2. Data, clocks and information sets

The surface source is the local 2019–2024 version of Kaggle's “S&P 500 Options (SPY) Implied Volatility 2019–24.” Kaggle's “SPY Daily EOD Options Quotes 2020–2022” (optionsDX) is a source check, not a replacement panel selected by fit performance. Kaggle's “SPY 1-minute data” supplies 2008-01-22–2021-05-06 intraday observations; FRED VIXCLS supplies index observations. Dataset links and the bibliography are in the [README](README.md#data-and-coverage). Raw market files are local, read-only inputs and are not distributed with this repository.

Annual JSON chains are parsed one day at a time. The data layer retains vendor fields and quote failures, checks duplicates, compares matched source prices and IVs, and records the source of the spot reference. A short-expiry parity proxy is explicitly not an observed underlying close and is never used to create returns. optionsDX references can also be inputs to the main source's spot construction, limiting independence of the cross-source comparison. [Quality report](results/published/data_quality.json) and [source comparison](results/published/source_crosscheck.csv) provide the retained diagnostics.

Minute timestamps are interpreted as bar starts after testing candidate time zones against regular-session completeness. Five-minute returns use the 09:30 open followed by closes of 09:34, 09:39, …, 15:59 bars. A full session contains 78 returns; a complete half-day candidate contains 42 and is not scaled to a full day. Every five-minute interval needs all constituent closes. Conflicting repeated timestamps invalidate that timestamp. Primary RV is the sum of squared intraday returns; RQ is `n/3 * sum(r⁴)`. Incomplete sessions remain missing for research. Overnight squared returns are a separate sensitivity, recomputed using adjacent XNYS sessions.

Daily inputs are reindexed to an explicit XNYS calendar. An origin is the end of session t after historical end-of-day predictors are available. A horizon-h label is the mean RV over t+1,…,t+h; only labels whose last session has occurred by t may enter estimation. Missing daily inputs, lag averages or target windows are never interpolated or carried. The input archive does not preserve release timestamps or revisions, so this is not a point-in-time executable closing-auction study.

The options window contains 1,510 requested sessions and 1,508 source-present dates. Only 1,046 dates produce converged SSVI surfaces and 642 complete research grids. The roughness calendar contains 3,347 sessions, with 3,343 complete RV observations. The tracked `SYN` option fixture is labelled synthetic and is used only by offline tests; it contributes no empirical result here.

## 3. Surface construction and numerical diagnostics

Expiry-specific put–call parity estimates `C−P = DF*(F−K)` from at least five distinct paired strikes within 10% of the spot reference. Validity requires `0.9 < DF ≤ 1.001` and `abs(log(F/S)) < 0.1`. When there are too few pairs, a previous observed day's valid same-expiry carry and rate may be reused for at most four calendar days. A fallback cannot seed another fallback. Invalid estimates remain rejected.

Calibration uses puts below F and calls at or above F. Black-76 IV is solved from bid/ask mids with strict price bounds; vendor IV is not substituted. Positive bids, noncrossed prices, relative spread ≤0.5, vega ≥1e-6 and 7–730 DTE are fixed restrictions. Maturity is ACT/365, k=log(K/F), and total variance is w=IV²T. SPY's American exercise feature and dividends remain limitations of this European-equivalent construction.

Raw SVI fits each eligible expiry with seven or more strikes using `w(k)=a+b*(rho*(k−m)+sqrt((k−m)²+sigma²))`. SSVI jointly fits a date with at least five usable expiries, monotone ATM total variance, and power-law phi. Both use the registered SLSQP settings and mean-one vega weights. Only converged finite-positive fits enter research; an initial-value fallback is not counted as a calibration.

| DTE bucket | Accepted SVI slices | SVI IV RMSE | SSVI IV RMSE |
| --- | ---: | ---: | ---: |
| 7–30 | 4,784 | 1.825103 | 4.560102 |
| 31–90 | 1,523 | 1.487128 | 3.552121 |
| 91–180 | 363 | 1.010180 | 2.085923 |
| 181–365 | 2,441 | 0.606272 | 1.144737 |
| 366–730 | 4,422 | 0.402533 | 0.632367 |

RMSE is unweighted IV error in vol points, aggregated over each model's scored quotes, not an assertion of identical model coverage. There are 13,548 SVI attempts, 13,533 accepted fits and 15 failed fits. Of the accepted slices, 105 fail butterfly checks. Analytic density diagnostics use at least 801 points over [-2,2], positive variance and wing constraints. Calendar checks report 1,969,554 SVI grid violations among 9,752,976 tested points and 109 ATM-theta violations among 12,176 pairs. Accepted SSVI slices have zero butterfly violations on the tested grid. [The complete surface table](results/published/surfaces_summary.csv) retains additional model and period denominators. A finite grid cannot establish global absence of arbitrage.

TODO(Paritosh): interpretation

## 4. Surface PCA

The registered surface vector consists of 55 SSVI IV coordinates: eleven log-moneyness values from −0.30 to 0.20 at spacing 0.05, across 30, 60, 90, 180 and 365 days. The monotone ATM curve is interpolated only within fitted maturities. Strikes outside observed support are flagged; their mean fraction in complete grids is 25.2195%. Complete vectors are differenced only between consecutive XNYS sessions, then centered without coordinate standardization.

| Requested sample | Complete grids | Consecutive changes | PC1 | PC2 | PC3 | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 642 | 534 | 83.7132% | 7.2797% | 4.5929% | 4.4143% |
| 2019–2021 | 476 | 389 | 84.2072% | 7.3114% | 5.0667% | 3.4147% |
| 2022–2024 | 166 | 144 | 82.6987% | 11.1867% | 4.3239% | 1.7907% |
| Feb–Apr 2020 | 53 | 47 | 90.0705% | 6.0339% | 2.5529% | 1.3427% |

The full changes run from 2019-01-03 to 2022-10-24. The nominal 2022–2024 group has changes only in 2022; it does not establish dynamics in 2023–2024. Missing surfaces are not bridged. Component signs put the largest-absolute loading positive. [All loadings, absolute correlations and principal angles](results/published/pca.csv) are reported without assigning level/slope/curvature names. The separate local snapshot/test command's standardized total-variance PCA is not this study.

TODO(Paritosh): interpretation

## 5. Implied versus realized variance

### Thirty-day option-strip variance

A Cboe-style discrete OTM strip uses parity F and DF, strike-spacing weights, and the K0 correction. At least seven strikes, including two on each side of K0, are required. K0 uses the average valid call and put mids. The nearest eligible expiries bracket 30 days within 7–60 DTE; interpolation is in total variance. Missing brackets, invalid strips and negative integrals remain unavailable. Neither maturity nor strike tails are extrapolated.

The observed-only variant is available on 395 dates and the interior-SVI-filled variant on 394. Interior filling preserves observed quotes and inserts only absent strikes between observed endpoints using a converged, butterfly-passing SVI slice. The two variants have 394 paired dates, with the same maturity brackets on 392. Different brackets occur on 2020-03-09 and 2020-03-13. Observed coverage is 2, 151, 160, 81, 0 and 1 dates in 2019 through 2024.

| Variant | Available dates | VIX correlation | VIX RMSE, vol points | Mean gap, vol points |
| --- | ---: | ---: | ---: | ---: |
| Observed | 395 | 0.995408 | 1.207940 | −0.667838 |
| Interior SVI filled | 394 | 0.994686 | 1.197637 | See published table |

The [comparison table](results/published/implied_var_vs_vix.csv) reports finite-strike support, filling counts and failure statuses. Correlations use each variant's same-date VIX intersection. SPY options, finite tails, quality filters and American exercise prevent this approximation from being an exact SPX VIX reconstruction.

### Ex-post spreads and settlement cash

The primary spread is `(VIX/100)² − 252*mean(RV[t+1:t+21])`. It needs all 21 future sessions. The overnight sensitivity adds squared open-to-previous-close returns on adjacent XNYS sessions. This realized ex-post quantity is not an estimate available at the origin of the conditional risk-neutral-minus-physical expectation.

| Source and sample | RV definition | n | Mean annual VRP | Positive fraction |
| --- | --- | ---: | ---: | ---: |
| VIX, individual | Intraday | 2,813 | 0.021567 | 93.8500% |
| VIX, individual | Intraday + overnight | 2,813 | 0.008365 | 87.4156% |
| VIX, paired | Intraday | 197 | 0.075523 | 97.9695% |
| SPY observed, paired | Intraday | 197 | 0.071160 | 97.9695% |
| VIX, paired | Intraday + overnight | 197 | 0.041818 | 96.4467% |
| SPY observed, paired | Intraday + overnight | 197 | 0.037455 | 96.4467% |

Among 2,855 VIX origins, 21 targets lack future RV inside the sample and 21 are right-censored. The 591 SPY-era origins have 197 valid targets, 373 unavailable implied values and 21 right-censored targets. SPY/VIX comparisons use the paired sample, not unequal individual histories.

The unit-notional short-variance diagnostic chooses the first available monthly origin with no overlapping 21-session holding interval, without consulting future RV. Cash moves only at settlement, by `(21/252)*VRP`; equity starts at one. There are no leverage, reinvestment, transaction-cost or marked-to-market assumptions. VIX has 136 entries and 135 settlements due: 134 known, one missing; one additional position is outstanding. The missing payment due 2014-01-07 makes full-period cumulative cash and drawdown unavailable from that date. It is never skipped or replaced with zero.

In the separately rebased 2020 window, VIX intraday cash change is +0.028568 and maximum cash drawdown 0.012317. With overnight RV, they are −0.036481 and 0.061239. Sparse observed-SPY entries total fourteen: thirteen known payments and one outstanding. Their full-window cash sums are +0.037177 intraday and −0.023421 with overnight RV. These are settlement-cash diagnostics, not investable return estimates. [Distribution and cash outputs](results/published/vrp.csv) include yearly counts and missing-payment statuses.

TODO(Paritosh): interpretation

## 6. Forecasting and inference

Expanding direct regressions include an intercept, RV at t and trailing five- and 22-session RV means. HARQ adds the daily interaction `RV_t*sqrt(RQ_t)`, not a full HARQ-F specification. HAR+VIX adds VIX annual variance divided by 252. Training-only column scaling conditions ordinary least squares without regularization. Each fit requires 252 complete matured labels. Forecasts are floored at 1e-12 daily variance; the target is mean future daily RV, not an annualized quantity.

Gaussian constant-mean GARCH(1,1) fits close-to-close log returns, using the most recent contiguous return history and at least 252 returns. Its first forecast uses the last fitted innovation and conditional variance; later steps follow persistence recursion. Horizon forecasts average daily variances without annualization. All 2,855 origin fits succeed. Close-to-close inputs contain overnight variation, whereas the primary target is intraday-only.

| h | Common n | Model | MSE | QLIKE |
| ---: | ---: | --- | ---: | ---: |
| 1 | 2,579 | HAR-RV | 1.421849e-08 | −10.16578 |
| 1 | 2,579 | HARQ | 1.367939e-08 | 29452.49 |
| 1 | 2,579 | HAR+VIX | 1.324486e-08 | 177378.3 |
| 1 | 2,579 | GARCH | 4.661718e-08 | −9.980775 |
| 5 | 2,567 | HAR-RV | 1.266635e-08 | −10.04935 |
| 5 | 2,567 | HARQ | 1.197661e-08 | −10.08770 |
| 5 | 2,567 | HAR+VIX | 1.226959e-08 | 584515.5 |
| 5 | 2,567 | GARCH | 4.847916e-08 | −9.895334 |
| 22 | 2,516 | HAR-RV | 1.718044e-08 | −9.795517 |
| 22 | 2,516 | HARQ | 1.673301e-08 | −9.812781 |
| 22 | 2,516 | HAR+VIX | 1.404090e-08 | −9.818658 |
| 22 | 2,516 | GARCH | 6.371427e-08 | −9.698601 |

QLIKE is `log(forecast)+actual/forecast−1`. Its target-only difference from normalized QLIKE cancels in common-date pairwise comparisons. Floored forecasts are not removed: across successful forecasts there are fifteen HARQ floors at h=1, ten HAR+VIX floors at h=1 and six at h=5. Large QLIKE values above therefore remain in the published means. No specification or floor is retuned to these outcomes.

The earlier three-model comparison excludes HAR+VIX and has 2,831, 2,823 and 2,789 common origins. It is a separate sample. The observed-SPY secondary regression reaches at most 217 training labels against the fixed 252 minimum. It has no eligible forecast; secondary common losses, DM and MCS remain unavailable. This is not evidence for or against its incremental forecast value.

DM uses loss(HAR-RV) minus loss(comparator), Bartlett HAC lag h preserving session positions, and two-sided normal p-values. Positive statistics mean larger HAR-RV loss. Holm adjustment includes every pair within the relevant horizon/loss/group.

| h | Loss | HARQ: DM | Holm p | HAR+VIX: DM | Holm p |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | MSE | 0.9995 | 0.6351 | 1.3283 | 0.5522 |
| 1 | QLIKE | −3.1158 | 0.009173 | −2.1276 | 0.1001 |
| 5 | MSE | 1.3283 | 0.5523 | 0.5362 | 1.0000 |
| 5 | QLIKE | 6.5958 | 1.691602e-10 | −1.2952 | 0.5857 |
| 22 | MSE | 0.7935 | 1.0000 | 0.9672 | 1.0000 |
| 22 | QLIKE | 2.3429 | 0.1148 | 1.3664 | 0.3639 |

The 10% MCS uses method R, 1,000 stationary-bootstrap replications, seed 1729, and mean block length max(h,ceil(sqrt(n))). It operates on the longest contiguous common segment, earliest on ties. Thus its sample differs from the full common loss/DM sample.

| h | Segment n | Other common origins excluded | MSE included | QLIKE included |
| ---: | ---: | ---: | --- | --- |
| 1 | 1,832 | 747 | All four | HAR-RV |
| 5 | 1,828 | 739 | All four | HARQ, HAR+VIX |
| 22 | 1,811 | 705 | All four | All four |

The [published forecast table](results/published/horserace.csv) retains every pairwise statistic, segment date, MCS p-value and availability count. These tests use nested regression specifications, overlapping targets and finite samples; p-values are reported without a universal model-superiority claim.

TODO(Paritosh): interpretation

## 7. Roughness and a pricing prototype

Define log_sigma=0.5*log(RV). For moment orders q in {0.5,1,1.5,2,3} and session lags Delta=1,…,50, regress log mean absolute log_sigma increments to power q on log Delta; H is slope/q. Each moment needs at least 100 valid endpoint pairs, preserving gaps. All 50 lags are required. The observed pair counts range from 3,289 to 3,338.

| q | H | 95% percentile lower | Upper | R² |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.174334 | 0.145158 | 0.204776 | 0.993918 |
| 1 | 0.174791 | 0.143057 | 0.208344 | 0.995366 |
| 1.5 | 0.175663 | 0.140434 | 0.213353 | 0.995744 |
| 2 | 0.177007 | 0.137567 | 0.216999 | 0.995670 |
| 3 | 0.180557 | 0.130782 | 0.225109 | 0.994423 |

Intervals use 1,000 circular-block replications of length 100, seed 1729. Jointly aligned increment-moment vectors are resampled; concatenated price blocks that manufacture boundary jumps are not. All 1,000 replications are valid at each q. H(q=2) is preselected for pricing rather than chosen by smile fit; no clipping into the model domain occurs.

The descriptive rough-Bergomi exercise selects the first eligible 2019 date, 2019-01-02, and a passing expiry closest to 30 days, 2019-01-28 (26 DTE). Eleven evenly ranked strikes satisfy abs(log(K/F))≤0.2. Initial forward variance is the full filtered expiry's interpolated ATM IV², 0.038096, before strike subsampling. With H fixed, eta in {0.5,1,1.5,2} and rho in {−0.9,−0.7,−0.5,−0.3} form a 16-pair grid. Each uses 4,096 antithetic paths, 128 steps and common seed 1701.

Fifteen pairs produce finite scored smiles; eta=2, rho=−0.9 has a nonfinite smile and stays unscored. Minimum grid IV RMSE selects eta=2, rho=−0.7 at 2.793590 vol points. Independent seed 1702 and 16,384 paths give RMSE 2.471717 vol points. The normalized terminal mean is 0.999719 with paired Monte Carlo standard error 0.000248. Price standard errors use antithetic-pair means; price intervals and Black-76 vega conversions produce reported IV uncertainty. [Full outputs](results/published/roughness.csv) include each strike and failed grid status.

The parameter selection is in-sample, with one smile and fixed time resolution. Monte Carlo uncertainty does not include discretization bias, market-data uncertainty or model error. Roughness scaling of observed RV is not identification of a unique physical volatility process.

TODO(Paritosh): interpretation

## 8. Limitations and reproducibility

Coverage is selective, especially in 2023–2024. Missing sources, parity failures, nonconvergence and incomplete grids have different statuses and are not filled to create a six-year panel. Some retained grid strikes are model extrapolations. American exercise, dividends and spot-reference proxies affect the European-equivalent surface. Matching sources is not fully independent when they share spot references.

VIX is SPX-based while RV and options are SPY-based. Thirty calendar days and 21 trading sessions are not interchangeable. Intraday variance omits overnight movement; GARCH's close-to-close input includes it. Historical end-of-day alignment does not establish contemporaneous publication availability. Settlement-cash diagnostics have no marked-to-market pricing, transaction costs or investability assumptions. No synthetic-panel forecast or old daily-return-proxy result is used as historical evidence.

The combined `make research` command runs studies sequentially with single-thread numerical libraries, validated daily/per-origin checkpoints, and stage logs. Source fingerprints, code hashes, settings, dependency versions, seeds and runtimes are persisted with detailed outputs in the local cache. Six small numerical tables and four figures are published; raw data and detailed parquet files are not tracked. `make figures` regenerates figures solely from published tables. Exact setup and command names are in the [README](README.md#reproduce-and-verify).

Offline numerical and workflow tests pass on Python 3.11 and 3.12: 281 passed, two optional Torch checks skipped. Default tests neither access market files nor require network or the external data drive. The synthetic fixture is explicitly selected only in tests. A final clean-install check verifies packaging separately from the working environment.

## 9. Conclusion

The registered calculations and reporting artifacts are complete. Complete-sample, common-date, contiguous-segment and paired-implied results are distinguished throughout. The observed-SPY forecast comparison remains unavailable under its training rule, the VIX full cash path remains unavailable after a missing payment, and no global-arbitrage or trading-profitability conclusion is made. The numerical outputs support author review; interpretation and the final economic conclusion remain deliberately unwritten.

TODO(Paritosh): interpretation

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
