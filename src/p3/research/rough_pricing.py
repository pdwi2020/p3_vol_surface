"""Fixed-grid rough-Bergomi smile pricing with paired simulation errors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.implied_vol import black76_vega, implied_volatility
from p3.rbergomi import simulate_rbergomi

ETAS = (.5, 1., 1.5, 2.)
RHOS = (-.9, -.7, -.5, -.3)


def select_smile(panel, slices):
    """Closest passing 7-90 DTE expiry, with observed ATM bracketing."""
    passing = [row for row in slices if row.get("status") == "ok" and row.get("butterfly_pass")
               and 7 <= row["dte"] <= 90]
    for row in sorted(passing, key=lambda r: (abs(r["dte"] - 30), r["expiration"])):
        frame = panel.loc[pd.to_datetime(panel.expiration).eq(pd.Timestamp(row["expiration"]))].copy()
        frame = frame.loc[frame.log_moneyness.abs().le(.2)].sort_values("strike").drop_duplicates("strike")
        if len(frame) < 7 or frame.log_moneyness.min() > 0 or frame.log_moneyness.max() < 0:
            continue
        atm_iv = float(np.interp(0., frame.log_moneyness, frame.implied_vol))
        positions = np.rint(np.linspace(0, len(frame) - 1, min(11, len(frame)))).astype(int)
        selected = frame.iloc[positions].copy()
        selected["normalized_strike"] = selected.strike / selected.forward
        return selected, {"date": pd.Timestamp(selected.date.iloc[0]).date().isoformat(),
                          "expiration": row["expiration"], "dte": row["dte"], "ttm": row["dte"] / 365.,
                          "xi0": atm_iv**2, "strikes": len(selected)}
    return None, None


def price_smile(smile, *, h, eta, rho, xi0, n_paths, seed, n_steps=128):
    """OTM payoffs use forward units; uncertainty treats antithetic pairs as units."""
    if n_paths < 4 or n_paths % 2:
        raise ValueError("Use an even number of at least four antithetic paths.")
    ttm = float(smile.ttm.iloc[0])
    spot, _ = simulate_rbergomi(n_paths=n_paths, n_steps=n_steps, T=ttm, H=h, eta=eta, rho=rho,
                                xi0=xi0, S0=1., seed=seed, device="cpu")
    terminal = spot[:, -1]
    strikes = smile.normalized_strike.to_numpy()
    sign = np.where(smile.option_type.eq("put"), -1., 1.)
    payoffs = np.maximum(sign[None, :] * (terminal[:, None] - strikes[None, :]), 0.)
    half = n_paths // 2
    pairs = .5 * (payoffs[:half] + payoffs[half:])
    prices = pairs.mean(axis=0)
    standard_errors = pairs.std(axis=0, ddof=1) / np.sqrt(half)
    ivs = implied_volatility(price=prices, forward=1., strike=strikes, ttm=ttm,
                             option_type=smile.option_type.to_numpy())
    vega = black76_vega(forward=1., strike=strikes, ttm=ttm, vol=ivs)
    frame = pd.DataFrame({"kind": "pricing_strike", "normalized_strike": strikes,
                          "log_moneyness": np.log(strikes), "option_type": smile.option_type.to_numpy(),
                          "market_iv": smile.implied_vol.to_numpy(), "model_iv": ivs,
                          "price": prices, "price_standard_error": standard_errors,
                          "iv_standard_error": standard_errors / vega})
    for name, direction in (("iv_ci_lower", -1), ("iv_ci_upper", 1)):
        frame[name] = implied_volatility(price=prices + direction * 1.96 * standard_errors,
                                         forward=1., strike=strikes, ttm=ttm,
                                         option_type=smile.option_type.to_numpy())
    finite = np.isfinite(ivs).all()
    terminal_pairs = .5 * (terminal[:half] + terminal[half:])
    report = {"status": "ok" if finite else "nonfinite_smile", "h": h, "eta": eta, "rho": rho,
              "xi0": xi0, "n_paths": n_paths, "n_steps": n_steps, "seed": seed,
              "iv_rmse_vol_points": float(100 * np.sqrt(np.mean((ivs - smile.implied_vol.to_numpy())**2)))
              if finite else np.nan, "terminal_mean": float(terminal_pairs.mean()),
              "terminal_standard_error": float(terminal_pairs.std(ddof=1) / np.sqrt(half))}
    return frame, report


def pricing_study(smile, metadata, h, *, checkpoint=None):
    """Fix empirical q=2 H and ATM xi0 before the registered parameter grid."""
    if not np.isfinite(h) or not 0 < h < .5:
        return pd.DataFrame([{"kind": "pricing_status", "status": "h_outside_domain", "h": h}])
    if smile is None:
        return pd.DataFrame([{"kind": "pricing_status", "status": "no_eligible_smile", "h": h}])
    rows = []
    for eta in ETAS:
        for rho in RHOS:
            def build(e=eta, r=rho):
                try:
                    _, report = price_smile(smile, h=h, eta=e, rho=r, xi0=metadata["xi0"], n_paths=4096, seed=1701)
                    return report
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
                    return {"status": "simulation_failed", "eta": e, "rho": r, "error": type(error).__name__}

            report = checkpoint(f"grid-{eta:g}-{rho:g}", build) if checkpoint else build()
            rows.append({"kind": "pricing_grid", **metadata, **report})
    passing = [row for row in rows if row["status"] == "ok"]
    if not passing:
        return pd.DataFrame([*rows, {"kind": "pricing_status", "status": "no_successful_grid"}])
    best = min(passing, key=lambda row: row["iv_rmse_vol_points"])

    def final_build():
        try:
            frame, report = price_smile(smile, h=h, eta=best["eta"], rho=best["rho"], xi0=metadata["xi0"],
                                        n_paths=16384, seed=1702)
            return {"summary": report, "strikes": frame.to_dict("records")}
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
            return {"summary": {"status": "simulation_failed", "eta": best["eta"], "rho": best["rho"],
                                "h": h, "error": type(error).__name__}, "strikes": []}

    final = checkpoint("final", final_build) if checkpoint else final_build()
    rows.append({"kind": "pricing_final", **metadata, **final["summary"],
                 "grid_iv_rmse_vol_points": best["iv_rmse_vol_points"]})
    rows.extend({**metadata, **row, "stage": "independent_seed", "h": h, "eta": best["eta"], "rho": best["rho"]}
                for row in final["strikes"])
    return pd.DataFrame(rows)
