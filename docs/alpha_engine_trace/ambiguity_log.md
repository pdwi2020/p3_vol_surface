# P3 Ambiguity Log

- Free-data scope: the MVP uses SPY and yfinance snapshot data, not institutional SPX history.
- Forward proxy: the pipeline defaults to `F = S * exp((r-q) * ttm)` with `r=q=0` unless the config is changed.
- Surface representation: PCA runs on an aligned tenor x log-moneyness total-variance grid instead of unstable per-expiry parameter vectors.
- Variance-swap interpretation: the reported PnL is a proxy signal based on implied variance versus realized future variance, not a tradable production variance swap backtest.
