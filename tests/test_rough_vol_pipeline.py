from __future__ import annotations

import pandas as pd

from p3.rough_vol_pipeline import run_rbergomi_pipeline


def test_rough_vol_pipeline_smoke(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=32)
    spot = pd.Series([100.0 * (1.001**idx) for idx in range(len(dates))], index=dates)
    panel_date = dates[-2]
    option_panel = pd.DataFrame(
        {
            "date": [panel_date] * 5,
            "expiration": [panel_date + pd.Timedelta(days=30)] * 5,
            "dte": [30] * 5,
            "option_type": ["call"] * 5,
            "strike": [90.0, 95.0, 100.0, 105.0, 110.0],
            "implied_vol": [0.24, 0.22, 0.20, 0.21, 0.23],
            "spot": [float(spot.loc[panel_date])] * 5,
            "ttm": [30.0 / 365.0] * 5,
        }
    )
    monkeypatch.setattr("p3.rough_vol_pipeline.load_option_panel", lambda cfg: (option_panel, spot))
    monkeypatch.setattr(
        "p3.rough_vol_pipeline.calibrate_rbergomi_to_smile",
        lambda *args, **kwargs: ({"H": 0.1, "eta": 1.2, "rho": -0.6, "xi0": 0.04}, 0.01),
    )
    monkeypatch.setattr("p3.rough_vol_pipeline.variance_swap_rbergomi", lambda **kwargs: 0.05)
    payload = run_rbergomi_pipeline({"evaluation": {"var_swap_tenor_days": 21}}, tmp_path)
    assert set(payload["latest_forecasts"]) == {"har_rv", "garch11", "rbergomi"}
    assert set(payload["rolling_rmse"]) == {"har_rv", "garch11", "rbergomi"}
    assert payload["n_realized_variance_obs"] == 31
    assert (tmp_path / "rough_vol_forecast_comparison.json").exists()
