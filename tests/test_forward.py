import numpy as np
import pandas as pd
import pytest

from p3.forward import estimate_forwards, fit_curve_forward, fit_parity_forward


def test_parity_recovers_rates_dividends_forward_and_discount(synthetic_chain):
    chain = synthetic_chain()
    result = fit_parity_forward(chain)
    ttm = chain.ttm.iloc[0]
    assert result["forward_status"] == "parity"
    assert result["pair_count"] == 11
    assert result["rate"] == pytest.approx(0.04, abs=1e-12)
    assert result["dividend_yield"] == pytest.approx(0.015, abs=1e-12)
    assert result["discount_factor"] == pytest.approx(np.exp(-0.04*ttm))
    assert result["forward"] == pytest.approx(100*np.exp(0.025*ttm))


def test_causal_same_expiry_previous_day_fallback(synthetic_chain):
    first = synthetic_chain()
    second = synthetic_chain(date="2024-01-03", spot=101, strikes=[98, 100, 102])
    third = synthetic_chain(date="2024-01-04", strikes=[98, 100, 102])
    results = estimate_forwards(pd.concat([third, second, first], ignore_index=True))
    assert results.forward_status.tolist() == ["parity", "previous_day", "insufficient_pairs"]
    row = results.iloc[1]
    assert row.forward == pytest.approx(101*np.exp(0.025*second.ttm.iloc[0]))
    assert row.discount_factor == pytest.approx(np.exp(-0.04*second.ttm.iloc[0]))
    assert estimate_forwards(second).forward_status.iloc[0] == "insufficient_pairs"


def test_no_future_cross_expiry_cross_underlier_or_stale_fallback(synthetic_chain):
    sparse = synthetic_chain(strikes=[98, 100, 102])
    future = synthetic_chain(date="2024-01-03")
    result = estimate_forwards(pd.concat([future, sparse]))
    assert result.forward_status.tolist() == ["insufficient_pairs", "parity"]
    first = synthetic_chain()
    for sparse in [synthetic_chain(date="2024-01-08", strikes=[98, 100, 102]),
                   synthetic_chain(date="2024-01-03", expiry="2024-08-02", strikes=[98, 100, 102]),
                   synthetic_chain(date="2024-01-03", strikes=[98, 100, 102]).assign(underlier="OTHER")]:
        result = estimate_forwards(pd.concat([first, sparse]))
        assert result.forward_status.eq("insufficient_pairs").sum() == 1


@pytest.mark.parametrize("rate,dividend", [(1, 1), (-0.1, -0.1), (0.04, -0.5)])
def test_rejects_invalid_discount_and_carry(synthetic_chain, rate, dividend):
    result = fit_parity_forward(synthetic_chain(rate=rate, dividend=dividend))
    assert result["forward_status"] == "invalid_fit"
    assert np.isnan(result["forward"])


def test_duplicate_pairs_are_not_counted_twice_and_far_strikes_excluded(synthetic_chain):
    chain = synthetic_chain(strikes=[70, 90, 95, 100, 105, 110, 140])
    result = fit_parity_forward(pd.concat([chain, chain]))
    assert result["pair_count"] == 5
    assert result["forward_status"] == "parity"


class _FlatCurve:
    """Constant continuously compounded rate, so DF is exact by construction."""

    def __init__(self, rate=0.04, age=0):
        self._rate, self._age = rate, age

    def rate(self, date, ttm):
        del date
        return {"rate": self._rate, "discount_factor": float(np.exp(-self._rate * ttm)),
                "curve_age_days": self._age, "rate_status": "ok"}


def _add_early_exercise_premium(chain, beta):
    """Charge an ITM-put premium rising in K, as American exercise does."""
    chain = chain.copy()
    forward = chain.spot.iloc[0] * np.exp(0.025 * chain.ttm.iloc[0])
    itm_put = chain.option_type.eq("put") & (chain.strike > forward)
    premium = beta * (chain.strike - forward).where(itm_put, 0.0)
    for side in ("bid", "ask"):
        chain[side] = chain[side] + premium
    return chain


def test_curve_forward_recovers_the_forward_with_an_exogenous_discount(synthetic_chain):
    chain = synthetic_chain()
    ttm = chain.ttm.iloc[0]
    result = fit_curve_forward(chain, discount_factor=np.exp(-0.04*ttm), rate=0.04)
    assert result["forward_status"] == "curve_parity"
    assert result["atm_pair_count"] == 5
    assert result["forward"] == pytest.approx(100*np.exp(0.025*ttm))
    assert result["forward_mean"] == pytest.approx(result["forward"], abs=1e-9)
    assert result["forward_dispersion"] == pytest.approx(0.0, abs=1e-9)
    assert result["dividend_yield"] == pytest.approx(0.015, abs=1e-12)
    assert result["discount_factor"] == pytest.approx(np.exp(-0.04*ttm))


def test_american_premium_breaks_the_two_parameter_fit_not_the_one_parameter_fit(synthetic_chain):
    chain = _add_early_exercise_premium(synthetic_chain(), beta=0.10)
    ttm, truth = chain.ttm.iloc[0], 100*np.exp(0.025*chain.ttm.iloc[0])
    discount = float(np.exp(-0.04*ttm))
    assert fit_parity_forward(chain)["forward_status"] == "invalid_fit"
    result = fit_curve_forward(chain, discount_factor=discount, rate=0.04)
    assert result["forward_status"] == "curve_parity"
    assert result["discount_factor_parity"] > 1.001
    assert result["forward"] == pytest.approx(truth, rel=2e-3)
    # The slope bias is an order of magnitude larger than the residual forward error.
    assert (result["discount_factor_parity"] - discount) > 10 * abs(result["forward"]/truth - 1)


def test_inconsistent_near_atm_quotes_are_rejected_rather_than_averaged(synthetic_chain):
    chain = synthetic_chain()
    ttm = chain.ttm.iloc[0]
    corrupt = chain.option_type.eq("call") & chain.strike.eq(102.0)
    chain.loc[corrupt, ["bid", "ask"]] += 8.0
    result = fit_curve_forward(chain, discount_factor=np.exp(-0.04*ttm), rate=0.04)
    assert result["forward_status"] == "inconsistent_pairs"
    assert np.isnan(result["forward"])
    assert result["forward_dispersion"] > 0.005 * 100


def test_missing_or_implausible_curve_rates_block_the_fit(synthetic_chain):
    chain = synthetic_chain()
    for discount, rate in [(np.nan, 0.04), (1.5, 0.04), (0.98, np.nan), (0.0, 0.04)]:
        result = fit_curve_forward(chain, discount_factor=discount, rate=rate)
        assert result["forward_status"] == "missing_rate"
        assert np.isnan(result["forward"])


def test_curve_path_records_diagnostics_and_falls_back_without_chaining(synthetic_chain):
    curve = _FlatCurve()
    first = synthetic_chain()
    second = synthetic_chain(date="2024-01-03", spot=101, strikes=[98, 100, 102])
    third = synthetic_chain(date="2024-01-04", strikes=[98, 100, 102])
    results = estimate_forwards(pd.concat([third, second, first], ignore_index=True), curve=curve)
    assert results.forward_status.tolist() == ["curve_parity", "previous_day", "insufficient_pairs"]
    assert {"forward_cboe", "forward_dispersion", "discount_factor_parity",
            "curve_age_days"} <= set(results.columns)
    assert results.curve_age_days.iloc[0] == 0


def test_any_failed_status_may_use_the_previous_day_not_only_sparse_chains(synthetic_chain):
    curve = _FlatCurve()
    first = synthetic_chain()
    second = synthetic_chain(date="2024-01-03", spot=101)
    corrupt = second.option_type.eq("call") & second.strike.eq(102.0)
    second.loc[corrupt, ["bid", "ask"]] += 8.0
    alone = estimate_forwards(second, curve=curve)
    assert alone.forward_status.iloc[0] == "inconsistent_pairs"
    paired = estimate_forwards(pd.concat([first, second], ignore_index=True), curve=curve)
    assert paired.forward_status.tolist() == ["curve_parity", "previous_day"]
    assert paired.forward.iloc[1] == pytest.approx(101*np.exp(0.025*second.ttm.iloc[0]))
