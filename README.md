# P3 — Volatility Surface Dynamics & Forecasting

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/) [![Tests](https://img.shields.io/badge/tests-55%20passing%2C%202%20skipped-brightgreen.svg)]() [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> Free-data SVI/SSVI/rBergomi calibration + PCA surface factors + HAR-RV vs GARCH(1,1) realized-vol horserace, with an honest 125-day SPY accrual story.

## TL;DR

- **Smile calibration**: raw SVI smile fitting, an SSVI no-arbitrage envelope, and an rBergomi prototype on bundled SPY option panels in `data/fixtures/`.
- **Surface dynamics**: PCA on a fixed log-moneyness x tenor surface; PC1 explains the bulk of variance in the default fixture run.
- **Forecasting horserace**: HAR-RV (Corsi 2009) vs GARCH(1,1) (Bollerslev 1986) on a 125-trading-day SPY realized-variance proxy window from October 10, 2025 through April 10, 2026, scored with MSE + QLIKE (Patton 2011). At `h=1`, GARCH wins both losses; at `h=22`, GARCH wins both; at `h=5`, the two are very close.
- **Daily-snapshot accrual**: the bundled macOS scheduler helper runs weekday `17:05` SPY snapshots via `scripts/install_daily_snapshot_cron.sh`, so the panel can grow toward a roughly 30-trading-day implied-vol PCA window.

## Background

Volatility-surface modeling sits at the intersection of arbitrage-aware smile parameterizations (SVI, SSVI), rough-volatility dynamics (rBergomi), and time-series forecasting of realized variance (HAR, GARCH). This repo is a free-data MVP that puts those pieces on the same SPY workflow, with the discipline that **calibration quality and forecast skill are evaluated separately**.

The longer-horizon implied-vol PCA story is still gated by snapshot accrual. The repo ships with an offline fixture panel today, while the daily scheduler helper builds a larger live snapshot history in parallel.

## What's in the repo

- `src/p3/svi_calibration.py` — raw SVI smile fit
- `src/p3/ssvi.py` — SSVI no-arbitrage parameterization
- `src/p3/rbergomi.py` — rough-vol prototype
- `src/p3/surface_pca.py` — PCA on the aligned log-moneyness x tenor surface
- `src/p3/forecast_horserace.py` — HAR-RV vs GARCH(1,1) walk-forward comparison
- `src/p3/daily_snapshot.py` — incremental SPY option-chain snapshot helpers
- `scripts/daily_spy_snapshot.py` — one-shot snapshot runner
- `data/fixtures/spy_option_history.csv` — bundled fixture panel
- `configs/p3_config.yaml` — typed config (`seed: 42`)
- `tests/` — 55 passing + 2 skipped (MPS-only float64 paths skipped on CPU)
- `memo.md` — research memo

## Headline Result (default fixture run, 80 surface dates)

| Metric | Value |
| --- | ---: |
| Option rows | 5,760 |
| Surface dates | 80 |
| Calibrated smiles | 320 |
| Butterfly pass rate | 100.0% |
| Calendar pass rate | 100.0% |
| PCA EVR PC1 / PC2 / PC3 | 99.07% / 0.84% / 0.09% |
| Best surface model | mlp |
| Best surface RMSE | 9.12e-05 |

## Forecast Horserace (real 125-day SPY realized vol, October 10, 2025 -> April 10, 2026)

| Horizon | MSE winner | QLIKE winner |
| --- | --- | --- |
| `h=1` | GARCH(1,1) | GARCH(1,1) |
| `h=5` | GARCH (very close) | HAR (very close) |
| `h=22` | GARCH(1,1) | GARCH(1,1) |

The sample is small. The memo states that this is a methodological pattern, not a definitive empirical claim.

## How to Reproduce

```bash
git clone https://github.com/pdwi2020/p3_vol_surface.git
cd p3_vol_surface
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e .
make download    # cache current SPY snapshot from yfinance
make backtest    # default fixture pipeline (alias of make run)
make test        # 55 pass + 2 skip
```

To start the daily SPY-snapshot accrual on macOS, use the bundled scheduler helper in `scripts/install_daily_snapshot_cron.sh`.

## Methodology Highlights

- **SVI raw smile** (Gatheral 2004) with butterfly and calendar arbitrage checks
- **SSVI no-arbitrage envelope** (Gatheral & Jacquier 2014)
- **rBergomi prototype** (Bayer, Friz, & Gatheral 2016)
- **PCA** on a fixed log-moneyness x tenor grid
- **HAR-RV** (Corsi 2009) for heterogeneous autoregressive realized volatility
- **GARCH(1,1)** (Bollerslev 1986) iterated to multi-horizon variance forecasts
- **Loss functions**: MSE + QLIKE (Patton 2011) for comparison under a noisy realized-vol proxy

## Honest Caveats

- **125-day SPY window is small**: the realized-vol horserace is too short for a strong statistical claim.
- **Implied-vol PCA window is short**: the default story is still the 80-date fixture panel, while the live snapshot panel needs more accrual before it becomes a fair out-of-sample surface-forecast test.
- **rBergomi is a prototype**: the calibration loop works on bundled fixtures but is not benchmarked at production scale.
- **Free data only**: SPY via `yfinance` plus bundled fixtures. No SPX history, no institutional vendor feed, and no richer point-in-time metadata than the public source exposes.

## References

- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics* 7(2).
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics* 31.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. *Global Derivatives & Risk Management* presentation.
- Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance* 14(1).
- Bayer, C., Friz, P., & Gatheral, J. (2016). Pricing under rough volatility. *Quantitative Finance* 16(6).

## Project Context

This repo is project **P3** in a 5-project quant research portfolio prepared for buy-side QR internship applications for Summer 2027. The other four are:

- [`p1_factor_research`](https://github.com/pdwi2020/p1_factor_research) — cross-sectional equity factor research on Russell 3000 with BARRA and Almgren-Chriss capacity
- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker) — Avellaneda-Stoikov market maker with HJB derivation and a queue-reactive Glosten-Milgrom layer (flagship)
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb) — S&P 500 statistical arbitrage with multiple-testing control and SPA / Reality Check validation
- [`p5_gpu_mc_exotics`](https://github.com/pdwi2020/p5_gpu_mc_exotics) — GPU-accelerated Monte Carlo for exotic options on CUDA T4 (flagship)

## License

MIT. See `LICENSE`.
