# P3 Research Memo

## Question and current status

What drives SPY's implied-volatility surface, and does implied volatility
forecast realized volatility beyond HAR-type models?

The existing surface results are synthetic pipeline checks. They are not
empirical findings about SPY. Real historical options, minute bars and VIX
are available locally, but the revised historical study is still pending.

## Data

The tracked [synthetic test panel](data/fixtures/synthetic_option_panel.csv)
uses underlier `SYN` and source `synthetic`. Its explicit configuration is
[p3_fixture.yaml](configs/p3_fixture.yaml). It is not a fallback for missing
market data.

Local research inputs comprise daily SPY chains for 2019–2024, optionsDX
quotes for 2020–2022, minute bars for 2008–May 2021 and FRED VIXCLS. They
have not yet been normalized and cross-checked by the new data layer.

The optional snapshot utility has two archived SPY dates, 2026-04-09 and
2026-04-10. These cannot support a surface time-series study. A skipped log
entry does not establish that a daily collection schedule is operating.

## Surface representation

Both calls and puts are retained for a per-date/expiry parity regression
`C-P = DF*(F-K)` within 10% of spot. A valid fit needs five distinct paired
strikes, `0.9 < DF <= 1.001`, and `abs(log(F/S)) < 0.1`. With fewer pairs,
the previous observed day's valid same-expiry carry and rate may be reused
for at most four calendar days. Invalid fits are not replaced by spot.

Calibration uses OTM quotes only, with European-equivalent Black-76 IV
solved from the bid/ask midpoint. Vendor IV is retained for comparison.
Positive bids, noncrossed quotes, a relative spread cap of 0.5, maturities
of 7–730 days, strict price bounds and a vega floor of 1e-6 are required.
Maturity is ACT/365. Forward failures and retained quote counts are saved.

Raw SVI represents total variance as
`w(k) = a + b * (rho * (k-m) + sqrt((k-m)^2 + sigma^2))`, with
`k = log(K/F)`. The existing pipeline aligns fitted smiles to a fixed
tenor/moneyness grid and computes PCA of total-variance changes.

SSVI adds a joint surface representation. The rough Bergomi implementation
is a pricing prototype. Heston is background literature only and is not
calibrated in this project.

## Historical synthetic checks

The original synthetic run used 80 dates and 320 calibrated smiles. Saved
SVI PCA shares were 99.07%, 0.84% and 0.09%; SSVI shares were 89.14%,
10.60% and 0.26%. Both old numerical arbitrage checks passed every tested
synthetic point. The MLP surface RMSE was 9.12e-05 and the AR(1) variance
proxy Sharpe was 0.1321. These are properties of a generated test panel,
not evidence of forecasting ability on market data.

## Existing daily-return forecast comparison

The real SPY spot sample contains 125 dates, 2025-10-10 through 2026-04-10.
The target is squared daily log returns annualized by 252. Walk-forward
estimation uses 60 initial observations and horizons of 1, 5 and 22 days.

| Horizon | Model | MSE | QLIKE | n_obs |
| --- | --- | ---: | ---: | ---: |
| 1 | HAR | 1.6230e-03 | -3.5361 | 64 |
| 1 | GARCH | 1.5487e-03 | -3.5690 | 64 |
| 5 | HAR | 3.4571e-04 | -3.5546 | 60 |
| 5 | GARCH | 3.2469e-04 | -3.5503 | 60 |
| 22 | HAR | 1.4910e-04 | -3.6378 | 43 |
| 22 | GARCH | 1.2348e-04 | -3.6856 | 43 |

These losses have no accompanying significance tests. They do not establish
a statistically superior model. The proposed historical study will use
five-minute realized variance and a longer out-of-sample period.

## Limitations

SPY options are American, so exercise premia and dividends can distort
European-model parity and implied volatility. Quote quality, forward fits
and filtered coverage must be measured before fitting historical surfaces.
Finite-grid arbitrage diagnostics cannot prove global absence of arbitrage.
The existing variance signal is a proxy rather than variance-swap replication.
The realized-variance data end in May 2021, earlier than the options panel.

TODO(Paritosh): interpretation of the completed historical study.
