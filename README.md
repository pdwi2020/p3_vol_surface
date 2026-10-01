# P3 — Volatility Surface Dynamics

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/pdwi2020/p3_vol_surface/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/pdwi2020/p3_vol_surface/actions/workflows/ci.yml)

**What drives SPY's implied-volatility surface, and does implied volatility forecast realized volatility beyond HAR-type models?**

Six registered real-data studies are complete: SVI/SSVI construction, surface PCA, 30-day implied variance, ex-post variance spreads, historical forecasts, and roughness with a pricing prototype. [Design](docs/preregistration.md), [data conventions](docs/data_layer.md), and [research memo](memo.md) document the methods and unavailable results. Interpretation in the memo remains for the author.

## Data and coverage

Inputs are local and excluded from Git: Kaggle [“S&P 500 Options (SPY) Implied Volatility 2019–24”](https://www.kaggle.com/datasets/shankerabhigyan/s-and-p500-options-spy-implied-volatility-2019-24) (the local 2019–24 version), Kaggle [“SPY Daily EOD Options Quotes 2020–2022”](https://www.kaggle.com/datasets/kylegraupe/spy-daily-eod-options-quotes-2020-2022) (optionsDX source check), Kaggle “SPY 1-minute data” (2008-01-22–2021-05-06), and [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS). The data layer stream-parses annual option files, checks source overlap, and retains invalid-input diagnostics.

The options study requests 1,510 XNYS sessions in 2019–2024; 1,508 have source chains. Only 642 complete surface grids and 534 consecutive-session changes qualify for PCA. Its last change is **2022-10-24**: the requested six-year window is not a complete six-year panel. Primary RV ends in May 2021. The tracked [synthetic fixture](data/fixtures/synthetic_option_panel.csv), underlier `SYN`, is **test-only**, never a market-data fallback.

## Surface construction and PCA

IV is solved from OTM bid/ask mids using Black-76 and expiry-specific parity forwards; vendor IV is only a comparison field. Filters require positive bids, noncrossed quotes, relative spread ≤0.5, vega ≥1e-6, 7–730 DTE and strict price bounds. Parity needs five paired strikes within 10% of spot, `0.9 < DF ≤ 1.001`, and `abs(log(F/S)) < 0.1`; a valid previous-day same-expiry carry can be reused for at most four calendar days, never chained. Both models minimize mean-one vega-weighted total-variance residuals; reported IV RMSE is unweighted, in vol points.

| DTE bucket | SVI IV RMSE | SSVI IV RMSE |
| --- | ---: | ---: |
| 7–30 | 1.825103 | 4.560102 |
| 31–90 | 1.487128 | 3.552121 |
| 91–180 | 1.010180 | 2.085923 |
| 181–365 | 0.606272 | 1.144737 |
| 366–730 | 0.402533 | 0.632367 |

13,533 of 13,548 SVI attempts converge; 1,046 dates have converged SSVI fits. Among accepted SVI slices, 105 fail butterfly diagnostics. SVI has 1,969,554 calendar-grid violations among 9,752,976 checked points and 109 ATM-theta violations among 12,176 maturity pairs. SSVI has no butterfly violations on tested accepted slices. These finite-grid checks are not global arbitrage proofs. Full counts and denominators: [surface table](results/published/surfaces_summary.csv).

Registered PCA uses centered, **unstandardized IV changes**, with 55 coordinates: `k = -0.30,-0.25,…,0.20` and tenors 30, 60, 90, 180, 365 days. Only consecutive XNYS sessions with complete grids enter; no maturity extrapolation or differencing across missing dates. Mean model strike-extrapolation fraction is 25.2195%.

| Requested period | Complete grids | Changes | PC1 | PC2 | PC3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 642 | 534 | 83.7132% | 7.2797% | 4.5929% |
| 2019–2021 | 476 | 389 | 84.2072% | 7.3114% | 5.0667% |
| 2022–2024 | 166 | 144 | 82.6987% | 11.1867% | 4.3239% |
| Feb–Apr 2020 | 53 | 47 | 90.0705% | 6.0339% | 2.5529% |

The 2022–2024 changes actually cover 2022 only. Full-sample residual share is 4.4143%. [Loadings, sample dates and subspace comparisons](results/published/pca.csv) are retained without assigning qualitative component labels.

![Surface fit quality and IV PCA](results/published/figures/surface_pca.png)

## Implied variance and ex-post variance spreads

The 30-day SPY strip uses discrete OTM integration and total-variance interpolation between bracketing expiries. No tail fill or tenor extrapolation is permitted. Observed-only strips exist on **395 dates**; interior-SVI-filled strips on 394. Observed-only same-date VIX correlation is **0.995408**, RMSE **1.207940** vol points and mean gap **−0.667838** vol points. Coverage by year is 2, 151, 160, 81, 0, 1 for 2019–2024. This finite-strike American-SPY construction is not an exact SPX VIX replication. [Comparison table](results/published/implied_var_vs_vix.csv).

VRP here means an **ex-post** annualized implied-minus-next-21-session realized spread, not an origin-observable physical-expectation estimate. Primary RV is intraday-only; the separate sensitivity includes observed overnight squared returns.

| Implied source / sample | RV measure | Valid targets | Mean VRP | Positive fraction |
| --- | --- | ---: | ---: | ---: |
| VIX, full | Intraday | 2,813 | 0.021567 | 93.8500% |
| VIX, full | Intraday + overnight | 2,813 | 0.008365 | 87.4156% |
| VIX, paired with SPY | Intraday | 197 | 0.075523 | 97.9695% |
| SPY observed, paired | Intraday | 197 | 0.071160 | 97.9695% |

The monthly 21-session short-variance diagnostic is **settlement cash only**, not tradable marked-to-market performance. VIX has 136 entries, 134 known payments, one missing payment and one outstanding position at sample end. The missing payment due 2014-01-07 makes full-period cumulative cash unavailable; it is not treated as zero. Rebased 2020 VIX cash change is +0.028568 for intraday RV and −0.036481 with overnight RV. [Distribution, status and cash tables](results/published/vrp.csv).

![Implied-strip coverage and ex-post variance spreads](results/published/figures/implied_vrp.png)

## Historical forecasting and inference

At end-of-session origin t, expanding direct regressions use only training labels ending by t, with at least 252 complete labels. HAR-RV uses daily, 5-session and 22-session RV; HARQ adds `RV_t*sqrt(RQ_t)`; HAR+VIX adds `(VIX_t/100)²/252`. Gaussian GARCH(1,1) uses contiguous close-to-close returns. Targets are mean future **daily**, unannualized RV at 1, 5 and 22 sessions. Missing sessions remain missing. [Complete loss, availability, DM and MCS table](results/published/horserace.csv).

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

QLIKE is `log(forecast)+actual/forecast−1`; forecasts are floored at 1e-12. Across available forecasts, HARQ h=1 has 15 floors; HAR+VIX has 10 at h=1 and 6 at h=5. Large QLIKE values are retained, not trimmed or hidden. The longer three-model samples have n=2,831 / 2,823 / 2,789. All 2,855 GARCH origin fits succeed. HAR+SPY-IV30 reaches at most 217 training labels: **no forecast qualifies**, and its secondary inference is unavailable.

DM reports `loss(HAR-RV) − loss(comparator)` with Bartlett HAC lag h; positive statistics mean larger HAR-RV loss. Holm correction includes all model pairs within each horizon/loss/group.

| h | Loss | vs HARQ: DM / Holm p | vs HAR+VIX: DM / Holm p |
| ---: | --- | ---: | ---: |
| 1 | MSE | 0.9995 / 0.6351 | 1.3283 / 0.5522 |
| 1 | QLIKE | −3.1158 / 0.009173 | −2.1276 / 0.1001 |
| 5 | MSE | 1.3283 / 0.5523 | 0.5362 / 1.0000 |
| 5 | QLIKE | 6.5958 / 1.691602e-10 | −1.2952 / 0.5857 |
| 22 | MSE | 0.7935 / 1.0000 | 0.9672 / 1.0000 |
| 22 | QLIKE | 2.3429 / 0.1148 | 1.3664 / 0.3639 |

The 10% MCS uses 1,000 stationary-bootstrap replications, seed 1729, method R, on the **longest contiguous common segment**, not every date in the loss table.

| h | MCS n / excluded | MSE included | QLIKE included |
| ---: | ---: | --- | --- |
| 1 | 1,832 / 747 | All four | HAR-RV |
| 5 | 1,828 / 739 | All four | HARQ, HAR+VIX |
| 22 | 1,811 / 705 | All four | All four |

![Common-date forecasting losses](results/published/figures/forecast_losses.png)

## Roughness and descriptive pricing

For `log_sigma = 0.5*log(RV)`, moment scaling over 1–50 XNYS-session lags gives preselected **H(q=2)=0.177007**, 95% circular-block interval **[0.137567, 0.216999]**, R²=0.995670. All 1,000 joint increment-vector bootstrap replications succeed; block length 100, seed 1729. [All five q estimates, moments and pricing outputs](results/published/roughness.csv).

The first eligible smile is 2019-01-02, expiry 2019-01-28, 26 DTE and 11 strikes. H is fixed to the q=2 estimate and initial variance to the full filtered smile's ATM IV². The 16-pair rough-Bergomi grid selects eta=2, rho=−0.7: grid IV RMSE 2.793590 vol points; independent-seed 16,384-path RMSE **2.471717** vol points, 128 steps. One grid pair has a nonfinite smile and remains unscored. This is **in-sample descriptive pricing**, not held-out model selection; Monte Carlo intervals exclude discretization and model error.

![Roughness intervals and historical pricing prototype](results/published/figures/roughness_pricing.png)

## Reproduce and verify

Python 3.11 and 3.12 are supported. Offline verification: **281 passed, 2 skipped** on each; the two skips are optional Torch checks. No market files, network or external drive are needed for default tests. Network/lake tests require `--run-network` / `--run-lake` explicitly.

```bash
python3 -m venv .venv
make install PYTHON=.venv/bin/python
make lint PYTHON=.venv/bin/python
make test PYTHON=.venv/bin/python
.venv/bin/python -m vulture src scripts --min-confidence 80
```

For research, provide the local inputs described in [data conventions](docs/data_layer.md), set `P3_LAKE_DIR` to the annual chain directory and `P3_CACHE_DIR` to a separate cache directory on a data drive. `P3_DATA_DIR` defaults to `data/`; environment paths override YAML. Nothing writes into the input lake. Numerical libraries use one thread; stages run sequentially. Atomic per-date/per-origin checkpoints are validated before reuse, and caches record settings, source fingerprints, dependency versions, seeds and runtime.

```bash
make data PYTHON=.venv/bin/python
make research PYTHON=.venv/bin/python
make figures PYTHON=.venv/bin/python
```

`make research` runs all six studies and publishes the four figures. The combined verification took **208.101 seconds**, reusing surface/strip/roughness checkpoints and recomputing forecasts; this is not a cold-cache runtime. Logs/progress and the combined manifest live in `<cache>/research/full/`. Individual commands are `research-surfaces`, `research-implied`, `vrp`, `research-forecasts`, and `rough`; pass `--publish` through `SURFACE_RESEARCH_ARGS`, `IMPLIED_RESEARCH_ARGS`, `VRP_RESEARCH_ARGS`, `FORECAST_RESEARCH_ARGS`, or `ROUGH_RESEARCH_ARGS` for the complete registered samples. Partial benchmarks do not publish. `make surfaces`, `make pca` and `make run` are **local snapshot/test diagnostics**; their standardized total-variance PCA is not the historical IV PCA. `make horserace` retains a separate daily-return diagnostic, not the study above. `make clean` preserves research caches, data, environments and results. Optional `make download` / `make snapshot-today` download snapshots only; no collection schedule is installed.

Offline installation can use a prepared platform/Python-matched wheel directory: `PIP_NO_INDEX=1 PIP_FIND_LINKS="$PWD/.cache/wheels" make install PYTHON=.venv/bin/python`. Only small derived tables and figures in `results/published/` are tracked; raw inputs and detailed parquet outputs remain local.

## Limitations

American exercise/dividends, vendor quote quality and spot proxies affect European-equivalent IV/parity. Missing coverage is selective; model strike extrapolation remains in otherwise complete grids. VIX is SPX-based, while options/RV are SPY-based; 30 calendar days and 21 sessions differ, as do intraday and full-day variance. End-of-day availability is not a point-in-time publication archive. Nested regression comparisons, overlapping targets and restricted MCS segments limit inference. Roughness estimates use noisy observed RV and do not identify a unique physical process. There is no transaction-cost, tradability, marked-to-market, or profitability claim. Heston is background only, not a fitted model.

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

MIT license. See [LICENSE](LICENSE).
