from __future__ import annotations

import numpy as np
import pytest

from p3.rbergomi import (
    _model_smile,
    calibrate_rbergomi_to_smile,
    pricer_rbergomi,
    simulate_rbergomi,
    variance_swap_rbergomi,
)


def test_simulate_rbergomi_returns_expected_shape():
    spot, variance = simulate_rbergomi(
        n_paths=32,
        n_steps=12,
        T=0.25,
        H=0.10,
        eta=1.4,
        rho=-0.7,
        xi0=0.04,
        S0=100.0,
        seed=7,
    )
    assert spot.shape == (32, 13)
    assert variance.shape == (32, 13)


def test_variance_paths_stay_positive():
    _, variance = simulate_rbergomi(
        n_paths=256,
        n_steps=24,
        T=0.5,
        H=0.08,
        eta=1.8,
        rho=-0.85,
        xi0=0.05,
        seed=11,
    )
    assert np.all(variance > 0.0)


def test_high_h_smooth_case_produces_a_sabr_like_smile():
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    smile = _model_smile(
        strikes,
        T=0.5,
        S0=100.0,
        H=0.49,
        eta=0.9,
        rho=-0.5,
        xi0=0.04,
        n_paths=3000,
        n_steps=40,
        seed=123,
    )
    assert np.all(np.isfinite(smile))
    assert np.all(smile > 0.0)
    assert smile[0] > smile[2] > smile[-1]


def test_variance_swap_matches_closed_form_within_one_percent():
    T = 0.5
    _, variance = simulate_rbergomi(
        n_paths=5000,
        n_steps=64,
        T=T,
        H=0.10,
        eta=1.6,
        rho=-0.7,
        xi0=0.04,
        seed=19,
    )
    times = np.linspace(0.0, T, variance.shape[1])
    simulated = np.trapezoid(variance, times, axis=1).mean() / T
    closed_form = variance_swap_rbergomi(T=T, H=0.10, eta=1.6, xi0=0.04)
    assert abs(simulated - closed_form) / closed_form < 0.01


def test_roughness_sanity_check_uses_short_scale_variability():
    _, rough_variance = simulate_rbergomi(
        n_paths=128,
        n_steps=80,
        T=1.0,
        H=0.06,
        eta=1.5,
        rho=-0.7,
        xi0=0.04,
        seed=5,
    )
    _, smooth_variance = simulate_rbergomi(
        n_paths=128,
        n_steps=80,
        T=1.0,
        H=0.35,
        eta=1.5,
        rho=-0.7,
        xi0=0.04,
        seed=5,
    )
    rough_logv = np.log(rough_variance + 1e-12)
    smooth_logv = np.log(smooth_variance + 1e-12)
    rough_ratio = np.std(np.diff(rough_logv, axis=1)) / np.std(rough_logv[:, 5:] - rough_logv[:, :-5])
    smooth_ratio = np.std(np.diff(smooth_logv, axis=1)) / np.std(smooth_logv[:, 5:] - smooth_logv[:, :-5])
    assert rough_ratio > smooth_ratio


def test_calibration_round_trip_recovers_parameters_with_loose_mc_tolerance():
    true_params = {"H": 0.12, "eta": 1.35, "rho": -0.75, "xi0": 0.04}
    strikes = np.array([85.0, 92.5, 100.0, 107.5, 115.0])
    ivs = _model_smile(
        strikes,
        T=0.35,
        S0=100.0,
        n_paths=4000,
        n_steps=40,
        seed=321,
        **true_params,
    )
    fitted, rmse = calibrate_rbergomi_to_smile(
        strikes,
        ivs,
        T=0.35,
        S0=100.0,
        initial_guess={"H": 0.10, "eta": 1.0, "rho": -0.6, "xi0": 0.05},
        method="L-BFGS-B",
    )
    assert rmse < 0.03
    assert abs(fitted["H"] - true_params["H"]) / true_params["H"] < 0.15
    assert abs(fitted["eta"] - true_params["eta"]) / true_params["eta"] < 0.15
    assert abs(fitted["rho"] - true_params["rho"]) / abs(true_params["rho"]) < 0.15
    assert abs(fitted["xi0"] - true_params["xi0"]) / true_params["xi0"] < 0.15


def test_input_validation_raises_value_error():
    with pytest.raises(ValueError):
        simulate_rbergomi(n_paths=0, n_steps=10, T=0.2, H=0.1, eta=1.0, rho=0.0, xi0=0.04)
    with pytest.raises(ValueError):
        simulate_rbergomi(n_paths=10, n_steps=10, T=0.2, H=0.5, eta=1.0, rho=0.0, xi0=0.04)
    with pytest.raises(ValueError):
        simulate_rbergomi(n_paths=10, n_steps=10, T=0.2, H=0.1, eta=1.0, rho=1.0, xi0=0.04)


def test_simulation_is_deterministic_for_fixed_seed():
    spot_a, variance_a = simulate_rbergomi(
        n_paths=64,
        n_steps=20,
        T=0.3,
        H=0.10,
        eta=1.2,
        rho=-0.5,
        xi0=0.04,
        seed=77,
    )
    spot_b, variance_b = simulate_rbergomi(
        n_paths=64,
        n_steps=20,
        T=0.3,
        H=0.10,
        eta=1.2,
        rho=-0.5,
        xi0=0.04,
        seed=77,
    )
    np.testing.assert_allclose(spot_a, spot_b)
    np.testing.assert_allclose(variance_a, variance_b)


def test_pricer_returns_positive_call_premium():
    price = pricer_rbergomi(
        payoff_fn=lambda spot, variance: np.maximum(spot[:, -1] - 100.0, 0.0),
        n_paths=3000,
        n_steps=40,
        T=0.25,
        H=0.10,
        eta=1.4,
        rho=-0.7,
        xi0=0.04,
        S0=100.0,
    )
    assert price > 0.0


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_accelerator_execution_if_available(device: str):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable.")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable.")
    if device == "mps":
        try:
            torch.zeros(1, dtype=torch.float64, device="mps")
        except (TypeError, RuntimeError) as exc:
            pytest.skip(f"MPS does not support float64 on this platform: {exc}")
    spot, variance = simulate_rbergomi(
        n_paths=16,
        n_steps=10,
        T=0.1,
        H=0.10,
        eta=1.0,
        rho=-0.4,
        xi0=0.04,
        seed=3,
        device=device,
    )
    assert spot.shape == (16, 11)
    assert variance.shape == (16, 11)
