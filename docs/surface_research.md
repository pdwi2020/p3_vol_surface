# Historical surface study

The historical runner follows sections A and B of the
[preregistration](preregistration.md). It reads existing, price-derived
Kaggle OTM caches from `P3_CACHE_DIR`; it does not download data or change
quote filters. `make data` must have completed first. Source-cache output,
input and filtering-code fingerprints and registered settings are checked
before calibration. Historical cache storage must be separate from inputs.

Run a three-session benchmark first:

```sh
make research-surfaces PYTHON=python3 SURFACE_RESEARCH_ARGS='--limit 3'
```

Run all requested sessions and publish the two small headline tables:

```sh
make research-surfaces PYTHON=python3 SURFACE_RESEARCH_ARGS='--publish'
```

`--start` and `--end` select a smaller interval inside 2019-2024.
Truncated runs are labelled partial and cannot publish. Existing snapshot
`make surfaces` and `make pca` targets are unchanged. `make research` still
reports unavailable until the remaining studies are connected.

## Fits and acceptance

Each date fits raw SVI to every expiry with seven distinct strikes.
Failed fits are recorded without copying fallback parameters into the
accepted parameter series. SSVI requires at least five converged, finite,
positive raw slices. Those same accepted slices provide its ATM seed;
the existing monotone projection is retained. Supplying this seed avoids
repeating SVI calibration and makes the registered rho/eta/gamma initial
values explicit. The older SSVI entry point retains its existing default
initialization when no seed is supplied.

Finite positive converged fits can still have butterfly or calendar
violations. These are reported separately, not silently discarded or
described as a proof of continuous no-arbitrage. Diagnostics use 801
log-strikes over [-2,2], analytic density, positive variance, wing slopes,
adjacent accepted maturities and ATM total variance. Reported RMSE is
unweighted IV error in vol points, distinct from the weighted
total-variance fitting objective. Bucket RMSE pools squared quote errors,
not an average of slice RMSEs. Failure, unavailable and insufficient-quote
counts have separate columns; point and maturity-pair denominators are
reported explicitly.

## Grids and PCA

The grid contains 55 implied volatilities: eleven log-strikes at five
tenors (30, 60, 90, 180 and 365 calendar days). A grid is unavailable if
any tenor lies outside the fitted maturity range. The strike-extrapolation
flag checks support in both bracketing maturities; flagged strikes are
reported but not automatically removed. No daily values are filled.

PCA uses centered, unstandardized IV changes on consecutive XNYS sessions.
The first observation of each subperiod cannot contribute a change from
outside that period. At least 30 complete changes are required. Output
includes counts, variance shares, residual share, all loadings, pairwise
absolute loading correlations and three-dimensional principal angles.
No factor names or economic interpretations are assigned automatically.

## Checkpoints and outputs

The runner limits numerical libraries to one thread and takes an exclusive
cache lock. Each completed date is written atomically under
`P3_CACHE_DIR/research/surfaces/checkpoints/`. Checkpoints include input,
code, dependency-version and setting fingerprints, a report checksum and
runtime. Invalid checkpoints are rebuilt; unchanged completed days are
reused across runs with different date ranges. A stopped run can be resumed
with the same command. No scheduler is installed.

Each run has an isolated directory under `research/surfaces/runs/`:

- `svi_params.parquet` and `ssvi_params.parquet`: per-expiry parameters,
  acceptance statuses, quote counts and diagnostics, including SSVI
  theta(T), rho and phi(T).
- `iv_grid.parquet`: complete session grid with missing surfaces retained.
- `pca_fits.json`: per-period loadings, mean changes, shares and statuses.
- `surfaces_summary.csv` and `pca.csv`: numerical tables.
- `manifest.json`: reproducibility key, coverage and timings.

Full-sample `--publish` copies only the two CSVs into `results/published`.
The run identifier and JSON progress are printed to the terminal. Cache
files and source market data are never committed. Full-sample completion
means every requested date was processed, not that every fit succeeded.
