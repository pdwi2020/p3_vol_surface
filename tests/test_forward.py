import numpy as np
import pandas as pd
import pytest

from p3.forward import estimate_forwards, fit_parity_forward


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
