# P3 TODO

The MVP is complete. Remaining work is now the real upgrade list, not scaffold filler.

## Data Upgrade

- Replace `SPY` free/public snapshots with institutional SPX options history.
- Add proper rate and dividend curves instead of the current forward proxy.
- Accumulate enough daily snapshot history for `snapshot_cache` mode to support out-of-sample forecasting.

## Calibration Upgrade

- Add stronger initialization and multi-start calibration for noisier real data.
- Evaluate jump-wing or SSVI variants once institutional history is available.
- Tighten no-arbitrage tolerances and add repair logic for failed smiles.

## Forecast Upgrade

- Add exogenous realized-vol and VIX-term-structure features.
- Compare direct factor forecasting with state-space and sequence models.
- Add rolling retraining and regime-aware evaluation.

## Trading Upgrade

- Replace the current variance proxy with a fuller option-strip or OTC-style variance replication approximation.
- Add transaction-cost assumptions and signal-thresholding logic.
- Benchmark forecast and proxy PnL by tenor, moneyness bucket, and volatility regime.
