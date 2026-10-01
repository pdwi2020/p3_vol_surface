"""Data loading, fixture generation, and free-data snapshot download for P3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from p3.config import P3Config, load_config
from p3.forward import SUCCESS_STATUSES, estimate_forwards
from p3.implied_vol import filter_otm_quotes
from p3.svi_calibration import black_scholes_price, svi_total_variance

REQUIRED_OPTION_COLUMNS = [
    "date",
    "underlier",
    "expiration",
    "dte",
    "option_type",
    "strike",
    "bid",
    "ask",
    "mid",
    "implied_vol",
    "vendor_iv",
    "discount_factor",
    "vega",
    "relative_spread",
    "total_variance",
    "forward_status",
    "spot",
    "forward",
    "log_moneyness",
    "ttm",
    "volume",
    "open_interest",
    "source",
]


def _forward_proxy(spot: pd.Series | np.ndarray, ttm: pd.Series | np.ndarray, config: P3Config) -> np.ndarray:
    carry = config.market.risk_free_rate - config.market.dividend_yield
    return np.asarray(spot, dtype=float) * np.exp(carry * np.asarray(ttm, dtype=float))


def prepare_option_quotes(raw_df: pd.DataFrame, config: P3Config, *, source: str) -> pd.DataFrame:
    """Canonicalize both sides of a chain before parity fitting or OTM selection."""

    rename_map = {
        "openInterest": "open_interest",
        "optionType": "option_type",
    }
    df = raw_df.rename(columns=rename_map).copy()
    if "date" not in df.columns or "expiration" not in df.columns:
        raise ValueError("Option panel must include 'date' and 'expiration' columns.")

    df["date"] = pd.to_datetime(df["date"], format="mixed").dt.tz_localize(None).dt.normalize()
    df["expiration"] = pd.to_datetime(df["expiration"], format="mixed").dt.tz_localize(None).dt.normalize()
    if "underlier" in df.columns:
        df["underlier"] = df["underlier"].fillna(config.market.underlier)
    else:
        df["underlier"] = config.market.underlier
    df["underlier"] = df["underlier"].astype(str).str.upper()
    df["option_type"] = df["option_type"].astype(str).str.lower().str[0].replace({"c": "call", "p": "put"})
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["bid"] = pd.to_numeric(df.get("bid", np.nan), errors="coerce")
    df["ask"] = pd.to_numeric(df.get("ask", np.nan), errors="coerce")
    df["mid"] = (df["bid"] + df["ask"]) / 2
    vendor_column = next((name for name in ("vendor_iv", "impliedVolatility", "implied_vol")
                          if name in df.columns), None)
    df["vendor_iv"] = pd.to_numeric(df[vendor_column], errors="coerce") if vendor_column else np.nan
    df["spot"] = pd.to_numeric(df.get("spot", np.nan), errors="coerce")
    for name in ("volume", "open_interest"):
        values = df[name] if name in df else pd.Series(0, index=df.index)
        df[name] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).astype(int)

    df["dte"] = (df["expiration"] - df["date"]).dt.days
    df["ttm"] = df["dte"] / 365.0
    df["source"] = source

    mask = (
        df["option_type"].isin(["call", "put"])
        & np.isfinite(df["strike"])
        & np.isfinite(df["bid"])
        & np.isfinite(df["ask"])
        & np.isfinite(df["mid"])
        & np.isfinite(df["spot"])
        & (df["strike"] > 0)
        & (df["bid"] >= 0)
        & (df["ask"] >= df["bid"])
        & (df["mid"] > 0)
        & (df["spot"] > 0)
        & (df["ttm"] > 0)
        & (df["dte"] > 0)
    )
    columns = ["date", "underlier", "expiration", "dte", "option_type", "strike",
               "bid", "ask", "mid", "vendor_iv", "spot", "ttm", "volume", "open_interest", "source"]
    cleaned = df.loc[mask, columns].drop_duplicates(
        subset=["date", "underlier", "expiration", "option_type", "strike"], keep="last").copy()
    return cleaned.sort_values(["date", "expiration", "option_type", "strike"]).reset_index(drop=True)


def normalise_option_panel(raw_df: pd.DataFrame, config: P3Config, *, source: str) -> pd.DataFrame:
    """Fit parity on full chains, then solve European-equivalent OTM IVs.

    American SPY exercise premia can affect both estimates. Vendor IVs are
    retained only for comparison. No supplied forward, IV or mid is trusted.
    """
    quotes = prepare_option_quotes(raw_df, config, source=source)
    if quotes.empty:
        cleaned = pd.DataFrame(columns=REQUIRED_OPTION_COLUMNS)
        cleaned.attrs["forward_diagnostics"] = []
        cleaned.attrs["quote_diagnostics"] = {
            "input_rows": len(raw_df), "canonical_rows": 0, "kept_rows": 0,
            "forward_fit_failures": 0,
        }
        return cleaned
    forwards = estimate_forwards(quotes, max_relative_spread=config.quote_filters.max_relative_spread)
    panel = quotes.merge(forwards, on=["underlier", "date", "expiration"], how="left", validate="many_to_one")
    cleaned = filter_otm_quotes(panel, **config.quote_filters.model_dump())
    cleaned = cleaned[REQUIRED_OPTION_COLUMNS].sort_values(
        ["date", "expiration", "option_type", "strike"]).reset_index(drop=True)
    cleaned.attrs["forward_diagnostics"] = forwards.to_dict("records")
    cleaned.attrs["quote_diagnostics"] = {
        "input_rows": len(raw_df), "canonical_rows": len(quotes), "kept_rows": len(cleaned),
        "forward_fit_failures": int((~forwards["forward_status"].isin(SUCCESS_STATUSES)).sum()),
    }
    return cleaned


def generate_synthetic_fixture(config: P3Config, *, n_dates: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a deterministic synthetic option panel for tests only."""

    periods = n_dates or config.simulation.synthetic_n_dates
    rng = np.random.default_rng(config.simulation.seed)
    dates = pd.bdate_range(config.simulation.synthetic_start_date, periods=periods)
    max_tenor = max(config.grid.tenors_days)
    k_grid = np.unique(np.r_[config.grid.log_moneyness, np.log(np.linspace(0.92, 1.08, 7))])

    level = np.zeros(periods, dtype=float)
    skew = np.zeros(periods, dtype=float)
    curvature = np.zeros(periods, dtype=float)
    spot = np.zeros(periods, dtype=float)
    spot[0] = 485.0

    for idx in range(1, periods):
        level[idx] = 0.88 * level[idx - 1] + rng.normal(0.0, 0.035)
        skew[idx] = 0.82 * skew[idx - 1] + rng.normal(0.0, 0.03)
        curvature[idx] = 0.75 * curvature[idx - 1] + rng.normal(0.0, 0.025)
        daily_vol = 0.009 + 0.004 * abs(level[idx - 1]) + 0.0015 * abs(curvature[idx - 1])
        spot[idx] = spot[idx - 1] * np.exp(rng.normal(0.0002, daily_vol))

    rows: list[dict[str, object]] = []
    for idx, date in enumerate(dates):
        for tenor_days in config.grid.tenors_days:
            ttm = tenor_days / 365.0
            term_scale = tenor_days / max_tenor
            base_iv = 0.14 + 0.03 * term_scale + 0.05 * level[idx]
            params = {
                "a": max(ttm * base_iv**2 * 0.75, 0.0004),
                "b": max(0.002, ttm * (0.18 + 0.05 * term_scale + 0.02 * curvature[idx])),
                "rho": float(np.clip(-0.45 + 0.25 * skew[idx], -0.95, 0.95)),
                "m": float(np.clip(-0.02 + 0.05 * skew[idx], -0.35, 0.35)),
                "sigma": max(0.05, 0.12 + 0.02 * term_scale + 0.01 * curvature[idx]),
            }
            min_total_var = float(np.min(svi_total_variance(k_grid, params)))
            if min_total_var <= 0:
                params["a"] += abs(min_total_var) + 0.001

            expiration = pd.Timestamp(date) + pd.Timedelta(days=int(tenor_days))
            forward = float(_forward_proxy(np.array([spot[idx]]), np.array([ttm]), config)[0])
            total_variance = svi_total_variance(k_grid, params)
            vols = np.sqrt(total_variance / ttm)
            strikes = forward * np.exp(k_grid)
            for option_type in ("call", "put"):
                mid_prices = black_scholes_price(forward=forward, strike=strikes, ttm=ttm, vol=vols,
                                                option_type=option_type,
                                                discount_factor=np.exp(-config.market.risk_free_rate * ttm))
                spread = np.minimum(np.maximum(0.01, 0.025 * mid_prices), 0.2 * mid_prices)
                for strike, log_moneyness, iv, mid_price, bid_ask_spread in zip(
                    strikes,
                    k_grid,
                    vols,
                    mid_prices,
                    spread,
                    strict=True,
                ):
                    rows.append(
                        {
                            "date": pd.Timestamp(date),
                            "underlier": "SYN",
                            "expiration": expiration,
                            "option_type": option_type,
                            "strike": float(strike),
                            "bid": float(mid_price - bid_ask_spread / 2.0),
                            "ask": float(mid_price + bid_ask_spread / 2.0),
                            "mid": float(mid_price),
                            "implied_vol": float(iv),
                            "spot": float(spot[idx]),
                            "forward": float(forward),
                            "log_moneyness": float(log_moneyness),
                            "ttm": float(ttm),
                            "volume": int(max(5, 120 - 160 * abs(log_moneyness) - tenor_days // 2 + rng.integers(0, 10))),
                            "open_interest": int(max(25, 250 - 220 * abs(log_moneyness) + rng.integers(0, 20))),
                            "source": "synthetic",
                        }
                    )

    panel = pd.DataFrame(rows)
    quotes = prepare_option_quotes(panel, config, source="synthetic")
    spot_df = quotes[["date", "spot"]].drop_duplicates().sort_values("date").reset_index(drop=True)
    return quotes, spot_df


def write_synthetic_fixture(config: P3Config) -> Path:
    panel, _ = generate_synthetic_fixture(config)
    fixture_path = config.fixture_file()
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(fixture_path, index=False)
    return fixture_path


def load_synthetic_fixture(config: P3Config) -> tuple[pd.DataFrame, pd.Series]:
    fixture_path = config.fixture_file()
    if not fixture_path.exists():
        raise FileNotFoundError(f"Missing synthetic test fixture: {fixture_path}")
    panel = pd.read_csv(fixture_path)
    if not panel["source"].eq("synthetic").all() or not panel["underlier"].eq("SYN").all():
        raise ValueError("The test fixture must be labelled synthetic with underlier SYN.")
    panel = normalise_option_panel(panel, config, source="synthetic")
    spot_series = panel[["date", "spot"]].drop_duplicates().sort_values("date").set_index("date")["spot"]
    return panel, spot_series


def _snapshot_root(config: P3Config) -> Path:
    return config.paths.cache_dir / config.market.underlier.lower()


def load_snapshot_cache(config: P3Config) -> tuple[pd.DataFrame, pd.Series]:
    history_path = _snapshot_root(config) / "options_snapshot_history.csv"
    spot_path = _snapshot_root(config) / "spot_history.csv"
    if not history_path.exists():
        raise FileNotFoundError(
            f"Missing snapshot cache at {history_path}. Run `make download` to obtain real quotes."
        )
    panel = pd.read_csv(history_path)
    panel = normalise_option_panel(panel, config, source="snapshot_cache")
    if spot_path.exists():
        spot_df = pd.read_csv(spot_path)
        spot_df["date"] = pd.to_datetime(spot_df["date"]).dt.tz_localize(None).dt.normalize()
        spot_series = spot_df.sort_values("date").set_index("date")["spot"]
    else:
        spot_series = panel[["date", "spot"]].drop_duplicates().sort_values("date").set_index("date")["spot"]
    return panel, spot_series


def load_option_panel(config: P3Config) -> tuple[pd.DataFrame, pd.Series]:
    if config.data_mode == "synthetic_fixture":
        return load_synthetic_fixture(config)
    if config.data_mode == "snapshot_cache":
        return load_snapshot_cache(config)
    raise ValueError("config.data_mode must be one of: synthetic_fixture, snapshot_cache")


def _maybe_fetch_aux_history(root: Path) -> list[str]:
    messages: list[str] = []
    try:
        import yfinance as yf

        aux_rows = []
        for ticker in ("^VIX", "^VIX3M"):
            history = yf.Ticker(ticker).history(period="6mo", auto_adjust=False)
            if history.empty:
                messages.append(f"{ticker}: no data returned")
                continue
            history = history.reset_index()
            history["date"] = pd.to_datetime(history["Date"]).dt.tz_localize(None).dt.normalize()
            history["ticker"] = ticker
            history["close"] = history["Close"]
            aux_rows.append(history[["date", "ticker", "close"]])
        if aux_rows:
            pd.concat(aux_rows, ignore_index=True).to_csv(root / "aux_history.csv", index=False)
    except Exception as exc:  # pragma: no cover - auxiliary path is best-effort
        messages.append(str(exc))
    return messages


def download_live_snapshot(config: P3Config) -> dict[str, object]:
    """Download the current SPY option snapshot and cache it under the drive."""

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - install path tested via make install
        raise RuntimeError("yfinance is required for live snapshot downloads.") from exc

    root = _snapshot_root(config)
    root.mkdir(parents=True, exist_ok=True)

    ticker = yf.Ticker(config.market.underlier)
    spot_history = ticker.history(period=config.market.live_history_period, auto_adjust=False)
    if spot_history.empty:
        raise RuntimeError(f"No price history returned for {config.market.underlier}.")
    spot_history = spot_history.reset_index()
    date_column = "Date" if "Date" in spot_history.columns else spot_history.columns[0]
    spot_history["date"] = pd.to_datetime(spot_history[date_column]).dt.tz_localize(None).dt.normalize()
    spot_history["spot"] = pd.to_numeric(spot_history["Close"], errors="coerce")
    latest_date = pd.Timestamp(spot_history["date"].iloc[-1]).normalize()
    latest_spot = float(spot_history["spot"].iloc[-1])

    expirations = [pd.Timestamp(expiry) for expiry in ticker.options]
    expirations = [expiry for expiry in expirations if expiry > latest_date]
    expirations = sorted(expirations)[: config.market.max_snapshot_expiries]
    if not expirations:
        raise RuntimeError(f"No option expiries returned for {config.market.underlier}.")

    option_frames = []
    for expiration in expirations:
        chain = ticker.option_chain(expiration.strftime("%Y-%m-%d"))
        for option_type, frame in (("call", chain.calls), ("put", chain.puts)):
            if frame.empty:
                continue
            subset = frame[["strike", "bid", "ask", "impliedVolatility", "volume", "openInterest"]].copy()
            subset["date"] = latest_date
            subset["expiration"] = expiration
            subset["option_type"] = option_type
            subset["spot"] = latest_spot
            option_frames.append(subset)

    if not option_frames:
        raise RuntimeError(f"No option chain rows returned for {config.market.underlier}.")

    raw_quotes = prepare_option_quotes(pd.concat(option_frames, ignore_index=True), config, source="snapshot_cache")
    snapshot_path = root / f"snapshot_{latest_date.strftime('%Y%m%d')}.csv"
    raw_quotes.to_csv(snapshot_path, index=False)

    history_path = root / "options_snapshot_history.csv"
    if history_path.exists():
        existing = pd.read_csv(history_path)
        combined = pd.concat([existing, raw_quotes], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "expiration", "option_type", "strike"], keep="last")
    else:
        combined = raw_quotes
    combined = prepare_option_quotes(combined, config, source="snapshot_cache")
    combined.to_csv(history_path, index=False)
    normalized = normalise_option_panel(combined, config, source="snapshot_cache")

    spot_cache = spot_history[["date", "spot"]].dropna().copy()
    spot_cache["source"] = "yfinance"
    spot_cache.to_csv(root / "spot_history.csv", index=False)

    aux_messages = _maybe_fetch_aux_history(root)
    return {
        "underlier": config.market.underlier,
        "cache_dir": str(root),
        "snapshot_date": latest_date.strftime("%Y-%m-%d"),
        "n_expiries": len(expirations),
        "n_rows": int(normalized["date"].eq(latest_date).sum()),
        "raw_rows": int(len(raw_quotes)),
        "spot": latest_spot,
        "forward_method": "put_call_parity",
        "aux_messages": aux_messages,
    }


def main(config_path: str | Path | None = None) -> dict[str, object]:
    config = load_config(config_path)
    manifest = download_live_snapshot(config)
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(args.config)
