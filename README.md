# P3: Volatility Surface Dynamics

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/pdwi2020/p3_vol_surface/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/pdwi2020/p3_vol_surface/actions/workflows/ci.yml)

**What drives SPY's implied-volatility surface, and does implied volatility forecast realized volatility beyond HAR-type models?**

Six registered real-data studies are complete: SVI/SSVI construction, surface PCA, 30-day implied variance, ex-post variance spreads, historical forecasts, and roughness with a pricing prototype. [Design](docs/preregistration.md), [data conventions](docs/data_layer.md), and [research memo](memo.md) document the methods, the amendments and the unavailable results. Interpretation in the memo remains for the author.

## Data and coverage

Inputs are local and excluded from Git: Kaggle [“S&P 500 Options (SPY) Implied Volatility 2019–24”](https://www.kaggle.com/datasets/shankerabhigyan/s-and-p500-options-spy-implied-volatility-2019-24) (the local 2019–24 version), Kaggle [“SPY Daily EOD Options Quotes 2020–2022”](https://www.kaggle.com/datasets/kylegraupe/spy-daily-eod-options-quotes-2020-2022) (optionsDX source check), Kaggle “SPY 1-minute data” (2008-01-22–2021-05-06), [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS), and FRED constant-maturity Treasury yields DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2 and DGS5 (2010-01-04–2026-04-24). The data layer stream-parses annual option files, checks source overlap, and retains invalid-input diagnostics.

The options study requests 1,510 XNYS sessions in 2019–2024; 1,508 have source chains and 1,359 produce a complete research surface. 4,456,343 quotes survive filtering across 39,648 usable expiries; 149 sessions have fewer than five usable expiries, and all of them are 2023–2024 dates with no usable spot reference, because the minute bars end 2021-05-06 and optionsDX ends 2022. Primary RV ends in May 2021, which bounds the forecast sample rather than the surface sample. The tracked [synthetic fixture](data/fixtures/synthetic_option_panel.csv), underlier `SYN`, is **test-only**, never a market-data fallback.

Matched against optionsDX on 249, 252 and 247 overlapping 2020–2022 sessions, median absolute mid differences are 0.095, 0.060 and 0.095 and median absolute IV differences are 0.066, 0.041 and 0.063 vol points on 0.9–1.0 million jointly filtered quotes per year. OptionsDX spot references also feed the main source, so this is not a fully independent validation. [Comparison table](results/published/source_crosscheck.csv).

## Discount factors and forwards

Discount factors come from the Treasury curve, not from the option quotes. **Put-call parity cannot identify the discount factor from American options.** The early-exercise premium on the in-the-money leg grows with the strike, which steepens the fitted slope of `C-P` against `K` and biases a jointly estimated discount factor upward. On 2019 chains the two-parameter estimate exceeds one for every expiry under roughly 200 DTE, by a median 128 basis points, reaching 414 basis points in 2024; across the panel 52% to 91% of expiries per year exceed one. A `0.9 < DF <= 1.001` validity bound therefore rejected them: in 2019 it discarded 5,226 of 7,499 in-scope expiries, every one of which had at least five paired strikes and a median of 51.

Yields are converted to continuously compounded rates as `2*log(1 + y/2)`, interpolated linearly in maturity and held flat outside the pillars; a date without an observation reuses the most recent earlier curve for at most four calendar days. Only the forward is then fitted, by the Cboe rule `F = K* + (C-P)/DF` at the strike minimizing `abs(C-P)`, where the early-exercise premium is smallest. Acceptance requires five paired strikes within 10% of spot, a largest deviation among per-strike `K + (C-P)/DF` estimates of at most 0.5% of spot across the five strikes nearest `K*`, and `abs(log(F/S)) < 0.1`. Across six years, 39,628 of 39,653 in-scope expiries fit directly, 21 use the previous day's carry, and 4 fail.

The implied dividend yield `q = r - log(F/S)/T` validates the construction but is never filtered on. Its long-maturity median runs 1.73%, 1.30%, 0.95%, 1.32%, 1.71% and 1.27% for 2019 through 2024, against SPY's actual yield over the same years. Short maturities are uninformative about `q`: the `1/T` factor turns the gap between the option snapshot time and the spot reference time into tens of percent, so on 2019-01-09 the term structure of implied `q` runs 0.31% at 7–30 DTE to 1.73% beyond a year. The forward itself is unaffected, because it never uses the spot. The two-parameter discount factor is published per expiry beside the curve value so the bias stays a measured quantity.

## Surface construction and PCA

IV is solved from OTM bid/ask mids using Black-76 on the parity forward; vendor IV is only a comparison field. Filters require positive bids, noncrossed quotes, relative spread ≤0.5, vega ≥1e-6, 7–730 DTE and strict price bounds. Both models minimize mean-one vega-weighted total-variance residuals; reported IV RMSE is unweighted, in vol points.

| DTE bucket | Accepted SVI slices | SVI IV RMSE | SSVI IV RMSE |
| --- | ---: | ---: | ---: |
| 7–30 | 13,390 | 1.715114 | 4.138927 |
| 31–90 | 7,931 | 1.299900 | 3.487559 |
| 91–180 | 5,284 | 1.185364 | 2.654687 |
| 181–365 | 6,968 | 0.803130 | 1.610202 |
| 366–730 | 6,063 | 0.504404 | 0.896015 |

39,636 of 39,649 SVI attempts converge and 1,359 dates produce a converged SSVI surface, with no date failing for want of converged expiries. Among accepted SVI slices, 625 fail butterfly diagnostics with 23,190 violations among 31,748,436 checked points; SVI also has 7,479,062 calendar-grid violations among 30,659,877 checked points, a **24.4% rate**, and 655 ATM-theta violations among 38,277 maturity pairs. Fitting each expiry independently does not impose calendar consistency, and this is what that costs. SSVI, which is a surface, has no butterfly, calendar or theta violations on the tested grid. SSVI pays for that with fit quality: its RMSE is 1.8 to 2.7 times SVI's at every maturity bucket, and 4.14 vol points at the short end, because one power-law `phi(theta)` must span the whole term structure. These finite-grid checks are not global arbitrage proofs. Full counts and denominators: [surface table](results/published/surfaces_summary.csv).

Registered PCA uses centered, **unstandardized IV changes** from the SSVI surface, with 55 coordinates: `k = -0.30,-0.25,…,0.20` and tenors 30, 60, 90, 180 and 365 days. Only consecutive XNYS sessions with complete grids enter; no maturity extrapolation or differencing across missing dates. Mean model strike-extrapolation fraction is 10.7071%.

| Requested period | Complete grids | Changes | PC1 | PC2 | PC3 | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1,359 | 1,261 | 90.7904% | 5.3365% | 2.2328% | 1.6403% |
| 2019–2021 | 755 | 752 | 90.8555% | 5.4992% | 2.2117% | 1.4335% |
| 2022–2024 | 604 | 508 | 92.8233% | 3.2115% | 2.0338% | 1.9313% |
| Feb–Apr 2020 | 62 | 61 | 93.3340% | 4.0160% | 1.8093% | 0.8408% |

Changes run 2019-01-03 to 2024-12-27, so each requested period is now populated across its own span. [Loadings, sample dates and subspace comparisons](results/published/pca.csv) are retained without assigning qualitative component labels.

![Surface fit quality and IV PCA](results/published/figures/surface_pca.png)

## Implied variance and ex-post variance spreads

The 30-day SPY strip uses discrete OTM integration and total-variance interpolation between bracketing expiries in 7–60 DTE. No tail fill or tenor extrapolation is permitted. Observed-only strips exist on **1,358 dates**; interior-SVI-filled strips on 1,357. Observed-only same-date VIX correlation is **0.997972**, RMSE **0.645259** vol points and mean gap **−0.334740** vol points. Coverage by year is 251, 252, 251, 251, 195 and 158 for 2019–2024; the 2023 and 2024 shortfalls are the 55 and 94 sessions with no usable spot reference. This finite-strike American-SPY construction is not an exact SPX VIX replication. [Comparison table](results/published/implied_var_vs_vix.csv).

VRP here means an **ex-post** annualized implied-minus-next-21-session realized spread, not an origin-observable physical-expectation estimate. Primary RV is intraday-only; the separate sensitivity includes observed overnight squared returns.

| Implied source / sample | RV measure | Valid targets | Mean VRP | Positive fraction |
| --- | --- | ---: | ---: | ---: |
| VIX, full | Intraday | 2,813 | 0.021567 | 93.8500% |
| VIX, full | Intraday + overnight | 2,813 | 0.008365 | 87.4156% |
| VIX, paired with SPY | Intraday | 568 | 0.030953 | 93.6620% |
| SPY observed, paired | Intraday | 568 | 0.028783 | 92.9577% |
| VIX, paired with SPY | Intraday + overnight | 568 | −0.001316 | 84.3310% |
| SPY observed, paired | Intraday + overnight | 568 | −0.003485 | 83.6268% |

The paired sample is 2019-01-02 to 2021-04-07, so its mean sits on a window containing the 2020 crash; with overnight variance included both implied measures fall slightly below subsequent realized variance there. The monthly 21-session short-variance diagnostic is **settlement cash only**, not tradable marked-to-market performance. VIX has 136 entries, 134 known payments, one missing payment and one outstanding position at sample end. The missing payment due 2014-01-07 makes full-period cumulative cash unavailable; it is not treated as zero, and no lag tolerance was applied to the strict 21-session target window. [Distribution, status and cash tables](results/published/vrp.csv).

![Implied-strip coverage and ex-post variance spreads](results/published/figures/implied_vrp.png)

## Historical forecasting and inference

At end-of-session origin t, expanding direct regressions use only training labels ending by t, with at least 252 complete labels. HAR-RV uses daily, 5-session and 22-session RV; HARQ adds `RV_t*sqrt(RQ_t)`; HAR+VIX adds `(VIX_t/100)²/252`. Lag averages tolerate 1 of 5 and 2 of 22 missing sessions, which keeps one incomplete minute session from voiding 22 consecutive origins. Gaussian GARCH(1,1) uses contiguous close-to-close returns. Targets are mean future **daily**, unannualized RV at 1, 5 and 22 sessions, and that window stays strict. [Complete loss, availability, DM and MCS table](results/published/horserace.csv).

Two forecast rules are reported throughout under a `forecast_variant` column. **Floored** is the preregistered primary rule: a forecast below 1e-12 daily variance is raised to it. **Filtered** is the Bollerslev, Patton and Quaedvlieg (2016) insanity filter, added as a dated amendment: a forecast outside the range of its own training labels is replaced by that sample's mean. HARQ floors 19 forecasts at h=1 and HAR+VIX floors 10 at h=1 and 6 at h=5, against actuals near 1e-4, so under the floored rule those origins alone determine mean QLIKE. The filter replaces 84, 34 and smaller counts respectively. MSE is barely affected; QLIKE is transformed.

| h | Common n | Model | MSE (floored) | QLIKE (floored) | QLIKE (filtered) |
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

QLIKE is `log(forecast)+actual/forecast−1`. Large floored values are retained, not trimmed or hidden. All 2,855 GARCH origin fits succeed. HAR+VIX supplies 2,602, 2,598 and 2,581 forecasts against HAR-RV's 2,854, because VIX history starts later.

DM reports `loss(HAR-RV) − loss(comparator)` with Bartlett HAC lag h; positive statistics mean larger HAR-RV loss. Holm correction includes all model pairs within each horizon, loss and group. The filter changes these conclusions at h=1, which is the point of reporting both.

| h | Loss | Variant | vs HARQ: DM / Holm p | vs HAR+VIX: DM / Holm p | vs GARCH: DM / Holm p |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | MSE | floored | 1.0369 / 0.5995 | 1.3069 / 0.5738 | −2.8958 / 0.01923 |
| 1 | QLIKE | floored | −3.5234 / 0.002132 | −2.1275 / 0.1001 | −18.398 / 1.4e-74 |
| 1 | QLIKE | filtered | −6.6288 / 1.3e-10 | −4.3090 / 5.1e-05 | −18.398 / 1.4e-74 |
| 5 | QLIKE | floored | 6.6289 / 1.4e-10 | −1.2952 / 0.5857 | −10.479 / 3.2e-25 |
| 5 | QLIKE | filtered | 6.6289 / 1.4e-10 | 0.7159 / 0.4741 | −10.479 / 3.2e-25 |
| 22 | QLIKE | filtered | 2.2492 / 0.1470 | 0.3782 / 1.0000 | −1.6545 / 0.3921 |

The 10% MCS uses 1,000 stationary-bootstrap replications, seed 1729, method R. It now runs on **every common origin** rather than the longest contiguous segment, which previously began at 2014-01-27 and discarded 2010–2013. Both are published.

| h | Sample | n / excluded | First origin | MSE included | QLIKE included |
| ---: | --- | ---: | --- | --- | --- |
| 1 | Common origins | 2,600 / 0 | 2011-01-03 | All four | HAR-RV |
| 5 | Common origins | 2,588 / 0 | 2011-01-07 | All four | HARQ, HAR+VIX |
| 22 | Common origins | 2,537 / 0 | 2011-02-02 | All four | GARCH, HAR+VIX, HARQ |
| 1 | Contiguous segment | 1,853 / 747 | 2013-12-24 | All four | HAR-RV |
| 5 | Contiguous segment | 1,849 / 739 | 2013-12-24 | All four | HAR+VIX, HARQ |
| 22 | Contiguous segment | 1,832 / 705 | 2013-12-24 | All four | All four |

Confidence-set membership is identical under both forecast rules; only the DM statistics and mean losses move.

The predeclared surface check now runs. HAR+SPY-IV30 reaches 588 training labels and supplies 337, 333 and 316 forecasts over 2020-01-03 to 2021-05-06, against 217 and no forecast before. On those 336, 328 and 294 common origins it does **not** improve on HAR-RV: filtered MSE 1.0116e-07 against 7.3882e-08 at h=1, and filtered QLIKE −9.1171 against −9.3595. It remains inside the 10% MSE confidence set at h=1 (p=0.148). That sample is 16 months dominated by the 2020 crash and recovery, and it is not the long sample on which VIX is compared.

![Common-date forecasting losses](results/published/figures/forecast_losses.png)

## Roughness and descriptive pricing

For `log_sigma = 0.5*log(RV)`, moment scaling over 1–50 XNYS-session lags gives preselected **H(q=2)=0.177007**, 95% circular-block interval **[0.137567, 0.216999]**, R²=0.995670 on 3,347 sessions. Estimates across `q` in {0.5, 1, 1.5, 2, 3} run 0.174334 to 0.180557, so the scaling exponent is close to linear in `q`. All 1,000 joint increment-vector bootstrap replications succeed; block length 100, seed 1729. These inputs are unchanged by the forward work. [All five q estimates, moments and pricing outputs](results/published/roughness.csv).

The first eligible smile is 2019-01-02, expiry 2019-02-01, 30 DTE and 11 strikes. H is fixed to the q=2 estimate and initial variance to the full filtered smile's ATM IV². The 16-pair rough-Bergomi grid selects eta=2, rho=−0.7: grid IV RMSE 2.573556 vol points, independent-seed 16,384-path RMSE **2.319992** vol points, 128 steps. Two grid pairs have a nonfinite smile and remain unscored. **The selected eta is the largest on the registered grid and RMSE falls monotonically in eta**, so the optimum lies outside it and this RMSE overstates the parameterization's best achievable fit. This is in-sample descriptive pricing, not held-out model selection; Monte Carlo intervals exclude discretization and model error.

![Roughness intervals and historical pricing prototype](results/published/figures/roughness_pricing.png)

## Reproduce and verify

Python 3.11 and 3.12 are supported. Offline verification: **299 passed, 2 skipped** on each; the two skips are optional Torch checks. No market files, network or external drive are needed for default tests. Network/lake tests require `--run-network` / `--run-lake` explicitly.

```bash
python3 -m venv .venv
make install PYTHON=.venv/bin/python
make lint PYTHON=.venv/bin/python
make test PYTHON=.venv/bin/python
.venv/bin/python -m vulture src scripts --min-confidence 80
```

For research, provide the local inputs described in [data conventions](docs/data_layer.md), including `$P3_DATA_DIR/real/treasury_curve.parquet` with the six FRED yield columns, and set `P3_LAKE_DIR` to the annual chain directory and `P3_CACHE_DIR` to a separate cache directory on a data drive. `P3_DATA_DIR` defaults to `data/` and `P3_RATES_FILE` overrides the curve path; environment paths override YAML. Nothing writes into the input lake. Numerical libraries use one thread; stages run sequentially. Atomic per-date/per-origin checkpoints are validated before reuse against the option caches, the rate curve and the relevant source hashes, so a changed data layer invalidates dependent research rather than silently reusing it.

```bash
make data PYTHON=.venv/bin/python
make research PYTHON=.venv/bin/python
make figures PYTHON=.venv/bin/python
```

`make research` runs all six studies and publishes the four figures. A cold rebuild of the nine filtered option caches took **762 seconds** and the combined research run **1,037 seconds**, of which surfaces took 582 and forecasts 247; ingestion caches were reused. Logs, progress and the combined manifest live in `<cache>/research/full/`. Individual commands are `research-surfaces`, `research-implied`, `vrp`, `research-forecasts`, and `rough`; pass `--publish` through `SURFACE_RESEARCH_ARGS`, `IMPLIED_RESEARCH_ARGS`, `VRP_RESEARCH_ARGS`, `FORECAST_RESEARCH_ARGS`, or `ROUGH_RESEARCH_ARGS` for the complete registered samples. Partial benchmarks do not publish. `make surfaces`, `make pca` and `make run` are **local snapshot/test diagnostics**; their standardized total-variance PCA is not the historical IV PCA. `make horserace` retains a separate daily-return diagnostic, not the study above. `make clean` preserves research caches, data, environments and results. Optional `make download` / `make snapshot-today` download snapshots only; no collection schedule is installed.

Offline installation can use a prepared platform/Python-matched wheel directory: `PIP_NO_INDEX=1 PIP_FIND_LINKS="$PWD/.cache/wheels" make install PYTHON=.venv/bin/python`. Only small derived tables and figures in `results/published/` are tracked; raw inputs and detailed parquet outputs remain local.

## Limitations

American exercise and dividends still affect European-equivalent IV, and the forward is estimated where that premium is smallest rather than removed; nothing here de-Americanizes the quotes. Treasury par yields are treated as zero rates, worth a few basis points of curve error. Vendor quote quality and spot proxies remain; 149 sessions have no usable spot and are excluded rather than imputed. SVI's 24.4% calendar-violation rate means per-expiry fits are not jointly arbitrage-free, and the SSVI surface that the PCA rests on misses short maturities by about 4 vol points. VIX is SPX-based while options and RV are SPY-based; 30 calendar days and 21 sessions differ, as do intraday and full-day variance. End-of-day availability is not a point-in-time publication archive. Nested regression comparisons, overlapping targets and a stationary bootstrap applied across small sample gaps limit inference. The surface forecast check covers 16 months dominated by one crisis. Roughness estimates use noisy observed RV and do not identify a unique physical process. There is no transaction-cost, tradability, marked-to-market, or profitability claim. Heston is background only, not a fitted model.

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

MIT license. See [LICENSE](LICENSE).
