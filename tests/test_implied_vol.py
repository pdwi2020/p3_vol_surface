import numpy as np
import pandas as pd
import pytest

from p3.implied_vol import black76_price, black76_vega, filter_otm_quotes, implied_volatility
from p3.svi_calibration import black_scholes_price


@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("vol", [0.08, 0.25, 1.4, 3.0])
def test_black76_round_trip(side, vol):
    strikes = np.array([95.0, 100, 105])
    maturities = np.array([7, 30, 365, 730])[:, None] / 365
    price = black76_price(forward=100, strike=strikes, ttm=maturities, vol=vol,
                          option_type=side, discount_factor=0.97)
    solved = implied_volatility(price=price, forward=100, strike=strikes, ttm=maturities,
                                option_type=side, discount_factor=0.97)
    np.testing.assert_allclose(solved, vol, atol=1e-6)
    np.testing.assert_allclose(black76_price(forward=100, strike=strikes, ttm=maturities,
                                            vol=solved, option_type=side, discount_factor=0.97),
                               price, atol=1e-10)
    for i, maturity in enumerate(maturities[:, 0]):
        np.testing.assert_allclose(price[i], black_scholes_price(
            forward=100, strike=strikes, ttm=maturity, vol=vol,
            option_type=side, discount_factor=0.97), atol=1e-10)


def test_invalid_prices_inputs_and_nonconvergence_return_nan():
    result = implied_volatility(price=[-1, 0, 100, 101, np.nan], forward=100,
                                strike=100, ttm=1)
    assert np.isnan(result).all()
    for kwargs in ({"forward": -1}, {"ttm": 0}, {"discount_factor": 0}, {"option_type": "x"}):
        inputs = dict(price=10, forward=100, strike=100, ttm=1)
        inputs.update(kwargs)
        assert np.isnan(implied_volatility(**inputs))
    assert np.isnan(implied_volatility(price=20, forward=100, strike=100, ttm=1, max_vol=0.01))
    assert np.isnan(implied_volatility(price=20, forward=100, strike=100, ttm=1, maxiter=1))
    assert np.isnan(implied_volatility(price=10, forward=110, strike=100, ttm=1))


def test_vega_matches_finite_difference():
    args = dict(forward=101, strike=np.array([90, 100, 110]), ttm=0.5, discount_factor=0.98)
    numerical = (black76_price(**args, vol=0.250001) - black76_price(**args, vol=0.249999)) / 2e-6
    np.testing.assert_allclose(black76_vega(**args, vol=0.25), numerical, rtol=1e-8)


def test_otm_selection_and_quote_filters():
    frame = pd.DataFrame({"option_type": ["put", "call", "call", "put", "call"],
                          "strike": [90., 100., 110., 110., 90.]})
    frame["forward"], frame["discount_factor"], frame["dte"] = 100., 0.99, 30
    mid = black76_price(forward=100, strike=frame.strike, ttm=30/365,
                        vol=0.25, discount_factor=0.99, option_type=frame.option_type)
    frame["bid"], frame["ask"] = mid*0.99, mid*1.01
    frame["vendor_iv"] = 7.
    kept = filter_otm_quotes(frame)
    assert kept.index.tolist() == [0, 1, 2]
    np.testing.assert_allclose(kept.implied_vol, 0.25, atol=1e-10)
    for column, value in [("bid", 0), ("bid", -1), ("ask", -1), ("ask", 400),
                          ("dte", 6), ("dte", 731), ("discount_factor", np.nan)]:
        bad = frame.copy()
        bad[column] = value
        assert filter_otm_quotes(bad).empty
    wide = frame.copy()
    wide["ask"] = wide["bid"] * 2
    assert filter_otm_quotes(wide).empty
    assert not filter_otm_quotes(wide, max_relative_spread=0.7).empty
    assert filter_otm_quotes(frame, vega_floor=1e8).empty
    assert not filter_otm_quotes(frame, min_dte=30, max_dte=30).empty


def test_zero_time_and_zero_vol_prices_are_intrinsic():
    assert black76_price(forward=105, strike=100, ttm=0, vol=0.2, discount_factor=0.9) == 4.5
    assert black76_price(forward=95, strike=100, ttm=1, vol=0, option_type="put") == 5
