"""Ex-post implied-minus-realized variance and settlement-only cash diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.research.alignment import align_daily, finite_values, future_mean, require_sessions, xnys_sessions

HORIZON = 21
ANNUAL_SESSIONS = 252
MEASURES = ("intraday", "intraday_plus_overnight")
SOURCES = ("VIX", "SPY_IV30_observed")


def overnight_variance(opens, closes):
    """Observed open versus previous exchange-session close; no gap bridging."""
    require_sessions(opens.index)
    if not opens.index.equals(closes.index):
        raise ValueError("Open and close prices must share the same session index.")
    opens, closes = finite_values(opens), finite_values(closes)
    return np.log(opens.where(opens > 0) / closes.where(closes > 0).shift())**2


def settlement_dates(index):
    require_sessions(index)
    if index.empty:
        return pd.DatetimeIndex([], name="settlement_date")
    extended = xnys_sessions(index[0], index[-1] + pd.Timedelta(days=3 * HORIZON + 14))
    if len(extended) < len(index) + HORIZON:
        raise ValueError("Insufficient calendar extension for settlement dates.")
    return extended[HORIZON:len(index) + HORIZON].rename("settlement_date")


def variance_premium(rv, implied, overnight):
    """Keep t+1..t+21 targets separate from the information used for entry."""
    require_sessions(rv.index)
    if not rv.index.equals(implied.index) or not rv.index.equals(overnight.index):
        raise ValueError("All variance inputs must share the same session index.")
    rv, implied, overnight = (finite_values(s, nonnegative=True) for s in (rv, implied, overnight))
    dates = settlement_dates(rv.index)
    rows = []
    for measure, realized in zip(MEASURES, (rv, rv + overnight), strict=True):
        target = ANNUAL_SESSIONS * future_mean(realized, HORIZON)
        available = realized.notna().iloc[::-1].rolling(HORIZON, min_periods=1).sum().iloc[::-1].shift(-1)
        status = pd.Series("ok", index=rv.index)
        status.loc[target.isna()] = "missing_future_rv"
        status.loc[dates > rv.index[-1]] = "right_censored"
        status.loc[implied.isna()] = "missing_implied"
        rows.append(pd.DataFrame({
            "date": rv.index, "settlement_date": dates, "realized_measure": measure,
            "implied_variance": implied.to_numpy(), "future_realized_variance": target.to_numpy(),
            "future_observations": available.fillna(0).astype(int).to_numpy(),
            "vrp": (implied - target).to_numpy(), "status": status.to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def monthly_origins(implied):
    """One monthly entry with a nonoverlapping holding period, using only IV."""
    require_sessions(implied.index)
    values = finite_values(implied, nonnegative=True)
    next_available, last_month, positions = 0, None, []
    for position, (date, value) in enumerate(values.items()):
        month = date.to_period("M")
        if position < next_available or month == last_month or not np.isfinite(value):
            continue
        positions.append(position)
        next_available = position + HORIZON
        last_month = month
    return implied.index[positions]


def monthly_trades(panel):
    """Retain missing and right-censored payoffs without replacing the entry."""
    if panel.empty:
        return pd.DataFrame(columns=[*panel.columns, "cash_change"])
    if panel.realized_measure.nunique() != 1 or panel.date.duplicated().any():
        raise ValueError("Trade selection requires one realized measure and unique dates.")
    indexed = panel.set_index("date")
    origins = monthly_origins(indexed.implied_variance)
    trades = indexed.loc[origins].reset_index()
    trades["cash_change"] = HORIZON / ANNUAL_SESSIONS * trades.vrp
    return trades


def cash_equity(trades, index):
    """A missing payment already due invalidates the path from that date on."""
    require_sessions(index)
    if not trades.empty and trades.settlement_date.duplicated().any():
        raise ValueError("Settlement dates must be unique within a cash path.")
    changes = pd.Series(0.0, index=index)
    due = trades.loc[trades.settlement_date.isin(index)]
    if not due.empty:
        changes.loc[pd.DatetimeIndex(due.settlement_date)] = due.cash_change.to_numpy()
    equity = 1.0 + changes.cumsum(skipna=False)
    return pd.DataFrame({"date": index, "cash_change": changes.to_numpy(), "cash_equity": equity.to_numpy()})


def _periods(frame):
    return {"full": frame, **{str(year): part for year, part in frame.groupby(frame.date.dt.year)}}


def premium_summary(panel, *, scope="individual"):
    rows = []
    for period, part in _periods(panel).items():
        values = part.vrp.dropna()
        valid = part.loc[part.vrp.notna()]
        rows.append({"kind": "vrp_distribution", "scope": scope, "period": period,
                     "sessions": len(part), "available": len(values),
                     "first_origin": str(valid.date.min().date()) if len(valid) else None,
                     "last_origin": str(valid.date.max().date()) if len(valid) else None,
                     "implied_variance_mean": valid.implied_variance.mean(),
                     "realized_variance_mean": valid.future_realized_variance.mean(),
                     "vrp_mean": values.mean(), "vrp_median": values.median(),
                     "vrp_std": values.std(ddof=1), "vrp_q05": values.quantile(0.05),
                     "vrp_q95": values.quantile(0.95),
                     "positive_fraction": float((values > 0).mean()) if len(values) else np.nan})
        for status, count in part.status.value_counts().items():
            rows.append({"kind": "origin_status", "scope": scope, "period": period,
                         "status": status, "count": int(count)})
    return rows


def cash_summary(trades, index):
    """Calendar-year windows rebase cash to one without reselecting trades."""
    rows = []
    for period, dates in {"full": index, **{str(year): index[index.year == year]
                                          for year in sorted(set(index.year))}}.items():
        if dates.empty:
            continue
        due = trades.loc[trades.settlement_date.isin(dates)]
        path = cash_equity(trades, dates)
        missing = int(due.cash_change.isna().sum())
        complete = missing == 0
        status = "missing_payment" if missing else "ok" if len(due) else "no_settlements"
        metrics = {"cash_change_sum": np.nan, "ending_cash_equity": np.nan,
                   "max_cash_drawdown": np.nan, "max_cash_drawdown_fraction": np.nan}
        if complete and len(due):
            equity = np.r_[1.0, path.cash_equity.to_numpy()]
            peaks = np.maximum.accumulate(equity)
            metrics = {"cash_change_sum": float(due.cash_change.sum()),
                       "ending_cash_equity": float(equity[-1]),
                       "max_cash_drawdown": float(np.max(peaks - equity)),
                       "max_cash_drawdown_fraction": float(np.max((peaks - equity) / peaks))}
        rows.append({"kind": "settlement_cash", "scope": "rebased_window", "period": period,
                     "status": status, "entry_count": int(trades.date.isin(dates).sum()),
                     "due_count": len(due), "known_payments": int(due.cash_change.notna().sum()),
                     "missing_payments": missing, "outstanding_at_end": int(
                         ((trades.date <= dates[-1]) & (trades.settlement_date > dates[-1])).sum()),
                     "initial_equity": 1.0, "notional": 1.0, **metrics})
    return rows


def vrp_study(minute, vix, spy, *, start="2010-01-01", end="2021-05-06"):
    """Align historical sources, retaining missing sessions and excluded dates."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    history_start = min(pd.Timestamp(minute.date.min()), start)
    frames = {}
    excluded = []
    for name, frame in (("minute", minute), ("vix", vix), ("spy", spy)):
        aligned = align_daily(frame.set_index("date"), str(history_start.date()), str(end.date()))
        frames[name] = aligned.data
        if not aligned.excluded.empty:
            excluded.append(aligned.excluded.reset_index().assign(source=name)[["date", "source", "exclusion_reason"]])
    minute_aligned = frames["minute"]
    rv = finite_values(minute_aligned.rv, nonnegative=True).where(minute_aligned.complete_session.eq(True))
    overnight = overnight_variance(minute_aligned.open, minute_aligned.close)
    implied = {"VIX": (frames["vix"].vix.where(frames["vix"].vix > 0) / 100)**2,
               "SPY_IV30_observed": frames["spy"].observed_variance}
    panels, trades, paths, summaries = [], [], [], []
    for source in SOURCES:
        lower = max(start, pd.Timestamp("2019-01-01")) if source == "SPY_IV30_observed" else start
        panel = variance_premium(rv, implied[source], overnight)
        panel = panel.loc[panel.date.between(lower, end)].assign(implied_source=source)
        panels.append(panel)
        for measure in MEASURES:
            part = panel.loc[panel.realized_measure.eq(measure)].copy()
            if part.empty:
                continue
            selected = monthly_trades(part)
            trades.append(selected)
            index = pd.DatetimeIndex(part.date)
            paths.append(cash_equity(selected, index).assign(implied_source=source, realized_measure=measure))
            for row in premium_summary(part) + cash_summary(selected, index):
                summaries.append({**row, "implied_source": source, "realized_measure": measure})
    daily = pd.concat(panels, ignore_index=True)
    for measure in MEASURES:
        pivot = daily.loc[daily.realized_measure.eq(measure)].pivot(index="date", columns="implied_source", values="vrp")
        common = pivot.dropna().index if len(pivot.columns) == 2 else pd.DatetimeIndex([])
        for source in SOURCES:
            paired = daily.loc[daily.implied_source.eq(source) & daily.realized_measure.eq(measure)
                               & daily.date.isin(common)]
            for row in premium_summary(paired, scope="paired_implied"):
                summaries.append({**row, "implied_source": source, "realized_measure": measure})
    summary = pd.DataFrame(summaries)
    summary["horizon_sessions"] = HORIZON
    summary["annual_sessions"] = ANNUAL_SESSIONS
    summary["implied_tenor_calendar_days"] = 30
    summary["ex_post_proxy"] = True
    summary["mark_to_market"] = False
    return {"daily": daily, "trades": pd.concat(trades, ignore_index=True),
            "cash_equity": pd.concat(paths, ignore_index=True), "summary": summary,
            "excluded_dates": pd.concat(excluded, ignore_index=True) if excluded else
            pd.DataFrame(columns=["date", "source", "exclusion_reason"])}
