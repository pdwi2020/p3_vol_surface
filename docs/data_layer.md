# Historical data conventions

`make data` reads local files only. Set `P3_LAKE_DIR` to the directory of
annual JSON files and `P3_CACHE_DIR` to a separate directory on a data drive.
`P3_DATA_DIR` holds the bundled inputs, including the Treasury curve described
below; `P3_RATES_FILE` overrides that one path.
The input directories must not overlap the cache. No download or synthetic
substitution occurs. `DATA_ARGS='--stage ingest'` builds only ingestion caches.

JSON parsing holds one date at a time. CSV parsing uses 100,000-row chunks,
retaining a boundary day between chunks. Parquet row groups each contain one
date, allowing later calculations to read daily slices. Duplicate date blocks
in the wide options source can be recombined through row-group metadata.
Numerical libraries use one thread under the Makefile. Cross-source medians
hold only numeric quote differences for one year, not full annual quote panels.

Cache writes use temporary files and atomic replacement. A completed-stage
manifest records input sizes and modification times, relevant source-code
hashes, settings and output metadata. Unchanged stages are reused on restart.
This is change detection, not a cryptographic checksum of raw market files.
Incomplete stages are rebuilt; existing completed files remain intact until
their replacements finish. No cache or raw market file belongs in version control.

## Options

The normalized schema retains both calls and puts, invalid quotes and missing
vendor fields. Mid is always `(bid + ask) / 2`; DTE is computed from dates.
Unknown volume and open interest remain missing in ingestion caches. The
existing calibration schema converts missing activity fields to zero, but
activity is not a quote filter. Vendor IV is retained only for comparison.

Kaggle spot-reference precedence is: an underlying price in the chain;
the same date's last regular-session minute-bar close; the optionsDX
`UNDERLYING_LAST`; finally a short-expiry parity-forward proxy. Each row
records `spot_source` and, for the proxy, `spot_proxy_dte`.

The proxy is **not an observed underlying close**. It fits `C-P = DF*(F-K)`
to at least five paired strikes within 10% of the strike minimizing `abs(C-P)`,
using the nearest qualifying expiry no more than seven calendar days away.
Both legs need positive bids and relative spread at most 0.5. The discount
must be in `(0.9, 1.001]` and the forward within the existing log-distance bound.
The proxy only centers the strike band for subsequent expiry-specific parity
fits. It is not suitable for underlying returns, nor does it establish the
true spot. Missing references are left missing; nothing is carried forward
or filled from future dates. American exercise and dividends remain caveats.

## Discount factors and forwards

Discount factors come from a Treasury curve, not from the option quotes.
`real/treasury_curve.parquet` holds FRED constant-maturity yields DGS1MO,
DGS3MO, DGS6MO, DGS1, DGS2 and DGS5 in percent, one row per date. They are
converted to continuously compounded rates as `2*log(1 + y/2)`, interpolated
linearly in maturity on that rate and held flat outside the pillars. A date
without an observation reuses the most recent earlier curve for at most four
calendar days; it is never carried further and never interpolated from a later
date. Treating a par yield as a zero rate leaves a few basis points of curve
error, two orders of magnitude below the bias this avoids.

Only the forward is fitted, by the Cboe rule `F = K* + (C-P)/DF` at the strike
minimizing `abs(C-P)`. Estimating the discount factor jointly from the slope
of `C-P` against `K` does not work on American options: the early-exercise
premium on the in-the-money leg grows with the strike, steepening the slope
and biasing the estimate upward, past one for most maturities under 200 DTE.
The two-parameter estimate is retained per expiry as `discount_factor_parity`
so that bias stays visible.

A fit is accepted when at least five paired strikes lie within 10% of the spot
reference, the largest deviation among per-strike `K + (C-P)/DF` estimates over
the five strikes nearest `K*` is at most 0.5% of spot, and
`abs(log(F/S)) < 0.1`. The implied dividend yield `q = r - log(F/S)/T` is
recorded but never filtered on: at short maturity the `1/T` factor turns the
gap between the option snapshot time and the spot reference time into tens of
percent, with the forward itself unaffected because it never uses the spot.
Only maturities beyond six months carry a meaningful `q`.

Quality caches apply the existing OTM, spread, DTE, price-bound and vega
filters, recomputing IV from prices and each source's own forward estimates.
The previous-observed-day fallback is preserved across annual boundaries and
triggers on any unsuccessful status; fallbacks cannot seed another fallback. A usable expiry has at least the
configured minimum number of distinct strikes after filtering (default seven).
Reported forward failures count eligible maturities only (default 7–730 DTE).
Counts distinguish raw rows, canonical rows, duplicates, kept quotes, missing
spot references and days with fewer than five usable expiries.

`source_crosscheck.csv` matches date, expiry, strike and option type over each
overlapping year. Midpoint coverage uses finite, noncrossed, nonnegative-bid
quotes with positive mids, including ITM and short-dated contracts. The IV
comparison uses the intersection of both sources' independently filtered OTM
quotes. Coverage denominators are each source's eligible quotes on overlapping
dates, not every quote in the year. IV differences are in unit volatility
(multiply by 100 for vol points). OptionsDX spot references used by Kaggle are
shared inputs, so the comparison is not a fully independent source validation.

## Minute bars

Naive timestamps are tested under Eastern, Central, Pacific and Mountain time,
including daylight saving. The selected zone maximizes the number of regular
sessions with 390 unique minute timestamps, then regular-session rows; ties
or no full sessions raise an error. The timestamps are interpreted as bar
starts. This convention must remain visible: the source filename alone does
not establish a timezone or timestamp convention.

The regular interval is 09:30 inclusive to 16:00 exclusive in New York.
IB timestamps can reflect the operator's selected timezone
([IB historical bars](https://interactivebrokers.github.io/tws-api/historical_bars.html));
the session interval follows [NYSE trading information](https://www.nyse.com/trade/trading-information).
Identical open/close observations at a repeated timestamp count once.
Conflicting repeated open/close values invalidate that timestamp rather than
choosing one arbitrarily. Both counts appear in the quality report.

Five-minute endpoints are closes of the 09:34, 09:39, …, 15:59 bars, preceded
by the 09:30 open. Thus a full day has 78 within-session log returns, including
the first five minutes. No prices are interpolated or forward-filled. Each
interval requires all five constituent closes; a missing endpoint also
invalidates the next return. RV is the sum of squared returns.

With `n` returns, bipower variation is
`(pi/2) * n/(n-1) * sum(abs(r[i] * r[i-1]))`, and realized quarticity is
`n/3 * sum(r[i]^4)`. These are daily, not annualized, quantities. The variation
framework is reviewed by [Mykland, Shephard and Sheppard](https://www.nuff.ox.ac.uk/Economics/papers/2012/mss120221.pdf).
The finite-sample `n/(n-1)` adjustment is applied to bipower variation.

Exactly 210 bars from 09:30 through 12:59 constitute a **half-day candidate**
with 42 returns. This is a bar-count classification, not a verified holiday
calendar. Incomplete sessions have missing primary RV/BV/RQ; `rv_observed`
retains the partial sum for diagnostics, not forecasting. Days below 385 bars
are counted separately, including half-day candidates.

Overnight variance is `log(today_open / previous_observed_close)^2`, reported
separately and never added to intraday RV. The first day, missing closes and
gaps exceeding four calendar days remain missing. The gap is recorded. This
is not a substitute for an exchange calendar. Closes are unadjusted, so
overnight and close-to-close returns may contain dividend effects.

## VIX and outputs

VIX stays in index points. `annualized_variance = (VIX/100)^2`. Holidays,
nonfinite values and nonpositive values remain missing; no forward fill.

Caches: `kaggle_iv/{year}.parquet`, `optionsdx/history.parquet`,
`minute_bars/daily.parquet`, `vix/daily.parquet`, and
`filtered/{source}/{year}.parquet` with companion forward diagnostics.
Published outputs: `results/published/data_quality.json` and
`results/published/source_crosscheck.csv`. Research estimates and conclusions
are outside this ingestion step.
