import numpy as np
import pandas as pd
import pytest

from p3.data.rates import PILLARS, ZeroCurve, load_zero_curve


@pytest.fixture
def curve_file(tmp_path):
    def build(rows=None):
        rows = rows if rows is not None else [
            ("2024-01-02", 5.40, 5.45, 5.30, 4.80, 4.33, 3.93),
            ("2024-01-03", 5.40, 5.44, 5.28, 4.78, 4.30, 3.90),
            ("2024-01-08", 5.39, 5.43, 5.26, 4.75, 4.26, 3.86),
        ]
        frame = pd.DataFrame(rows, columns=["date", *PILLARS])
        path = tmp_path / "curve.parquet"
        frame.to_parquet(path, index=False)
        return path
    return build


def test_percent_par_yields_become_continuous_zero_rates(curve_file):
    curve = load_zero_curve(curve_file())
    assert list(curve.columns) == sorted(PILLARS.values())
    expected = 2.0 * np.log1p(5.40 / 200.0)
    assert curve.loc[pd.Timestamp("2024-01-02"), 1 / 12] == pytest.approx(expected)
    assert curve.to_numpy().max() < 0.06


def test_interpolates_linearly_between_pillars_and_holds_wings_flat(curve_file):
    curve = ZeroCurve(load_zero_curve(curve_file()))
    date = "2024-01-02"
    one_month, three_month = curve.rate(date, 1 / 12)["rate"], curve.rate(date, 0.25)["rate"]
    midpoint = curve.rate(date, (1 / 12 + 0.25) / 2)["rate"]
    assert midpoint == pytest.approx((one_month + three_month) / 2)
    assert curve.rate(date, 0.01)["rate"] == pytest.approx(one_month)
    assert curve.rate(date, 40.0)["rate"] == pytest.approx(curve.rate(date, 5.0)["rate"])


def test_discount_factor_is_below_one_and_decreasing_in_maturity(curve_file):
    curve = ZeroCurve(load_zero_curve(curve_file()))
    factors = [curve.rate("2024-01-02", ttm)["discount_factor"] for ttm in (7 / 365, 0.5, 1.0, 2.0)]
    assert all(0.9 < factor < 1.0 for factor in factors)
    assert np.all(np.diff(factors) < 0)


def test_stale_dates_carry_forward_only_within_the_age_limit(curve_file):
    curve = ZeroCurve(load_zero_curve(curve_file()), max_age_days=4)
    quoted = curve.rate("2024-01-05", 1.0)
    assert quoted["rate_status"] == "ok"
    assert quoted["curve_age_days"] == 2
    assert quoted["rate"] == pytest.approx(curve.rate("2024-01-03", 1.0)["rate"])
    stale = curve.rate("2024-01-13", 1.0)
    assert stale["rate_status"] == "stale_curve"
    assert not np.isfinite(stale["discount_factor"])


def test_dates_before_the_curve_and_invalid_maturities_stay_missing(curve_file):
    curve = ZeroCurve(load_zero_curve(curve_file()))
    before = curve.rate("2023-12-01", 1.0)
    assert before["rate_status"] == "missing_curve"
    assert before["curve_age_days"] is None
    for ttm in (0.0, -1.0, np.nan):
        assert curve.rate("2024-01-02", ttm)["rate_status"] == "invalid_maturity"


def test_never_interpolates_a_rate_from_a_later_date(curve_file):
    curve = ZeroCurve(load_zero_curve(curve_file()))
    assert curve.rate("2024-01-04", 2.0)["rate"] == pytest.approx(curve.rate("2024-01-03", 2.0)["rate"])


def test_rejects_missing_pillars_duplicate_dates_and_empty_curves(curve_file, tmp_path):
    path = tmp_path / "short.parquet"
    pd.DataFrame({"date": ["2024-01-02"], "DGS1MO": [5.0]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing pillars"):
        load_zero_curve(path)
    duplicated = curve_file([("2024-01-02", 5.4, 5.4, 5.3, 4.8, 4.3, 3.9)] * 2)
    with pytest.raises(ValueError, match="valid and unique"):
        load_zero_curve(duplicated)
    with pytest.raises(ValueError, match="nonempty"):
        ZeroCurve(load_zero_curve(curve_file()).iloc[:0])


def test_implausible_quotes_are_dropped_before_interpolation(curve_file):
    curve = ZeroCurve(load_zero_curve(curve_file([
        ("2024-01-02", 99.0, 5.45, 5.30, 4.80, 4.33, 3.93)])))
    quoted = curve.rate("2024-01-02", 1 / 12)
    assert quoted["rate_status"] == "ok"
    assert quoted["rate"] == pytest.approx(2.0 * np.log1p(5.45 / 200.0))
