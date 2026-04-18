"""rough Bergomi Monte Carlo utilities.

Implements the rough Bergomi model of Bayer, Friz and Gatheral together with a
hybrid simulation scheme in the spirit of Bennedsen, Lunde and Pakkanen (2017).
The hybrid scheme is exact on the most recent ``kappa`` Brownian cells and uses
an optimal Riemann-sum approximation on earlier cells.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.linalg import cholesky
from scipy.optimize import brentq, differential_evolution, minimize

from p3.svi_calibration import black_scholes_price

try:  # pragma: no cover - torch is optional on CPU-only environments
    import torch
except ImportError:  # pragma: no cover - torch is optional
    torch = None


ArrayLike = float | Sequence[float] | NDArray[np.floating]


def _validate_inputs(n_paths: int, n_steps: int, T: float, H: float, eta: float, rho: float, kappa: int) -> None:
    if n_paths <= 0:
        raise ValueError("n_paths must be positive.")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")
    if T <= 0:
        raise ValueError("T must be positive.")
    if not 0.0 < H < 0.5:
        raise ValueError("H must lie strictly between 0 and 0.5.")
    if eta <= 0:
        raise ValueError("eta must be positive.")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between -1 and 1.")
    if kappa < 1:
        raise ValueError("kappa must be at least 1.")


def _resolve_xi_curve(xi0: ArrayLike, n_steps: int, T: float) -> NDArray[np.float64]:
    if np.isscalar(xi0):
        value = float(xi0)
        if value <= 0:
            raise ValueError("xi0 must be strictly positive.")
        return np.full(n_steps + 1, value, dtype=float)
    curve = np.asarray(xi0, dtype=float).reshape(-1)
    if curve.size == 0 or np.any(curve <= 0):
        raise ValueError("xi0 must contain strictly positive values.")
    if curve.size == n_steps + 1:
        return curve.astype(float, copy=True)
    if curve.size == 1:
        return np.full(n_steps + 1, float(curve[0]), dtype=float)
    source_grid = np.linspace(0.0, T, curve.size)
    target_grid = np.linspace(0.0, T, n_steps + 1)
    return np.interp(target_grid, source_grid, curve).astype(float)


def _optimal_b(k: int, alpha: float) -> float:
    return float(((k ** (alpha + 1.0) - (k - 1.0) ** (alpha + 1.0)) / (alpha + 1.0)) ** (1.0 / alpha))


@lru_cache(maxsize=64)
def _boundary_covariance(alpha: float, dt: float, kappa: int) -> NDArray[np.float64]:
    cov = np.zeros((kappa + 1, kappa + 1), dtype=float)
    cov[0, 0] = dt
    for k in range(1, kappa + 1):
        cov[0, k] = ((k * dt) ** (alpha + 1.0) - ((k - 1) * dt) ** (alpha + 1.0)) / (alpha + 1.0)
        cov[k, 0] = cov[0, k]
        cov[k, k] = ((k * dt) ** (2.0 * alpha + 1.0) - ((k - 1) * dt) ** (2.0 * alpha + 1.0)) / (2.0 * alpha + 1.0)
        for j in range(k + 1, kappa + 1):
            singular_points = [1.0] if k == 1 or j == 1 else None
            integral, _ = quad(
                lambda x, kk=k, jj=j, aa=alpha: (kk - x) ** aa * (jj - x) ** aa,
                0.0,
                1.0,
                points=singular_points,
                limit=200,
            )
            cov[k, j] = (dt ** (2.0 * alpha + 1.0)) * integral
            cov[j, k] = cov[k, j]
    jitter = 1e-14 * np.eye(kappa + 1)
    return cov + jitter


def _antithetic_normals_numpy(rng: np.random.Generator, shape: tuple[int, ...]) -> NDArray[np.float64]:
    n_paths = shape[0]
    half = (n_paths + 1) // 2
    base = rng.standard_normal((half, *shape[1:]), dtype=float)
    full = np.concatenate([base, -base], axis=0)
    return full[:n_paths]


def _simulate_numpy(
    *,
    n_paths: int,
    n_steps: int,
    T: float,
    H: float,
    eta: float,
    rho: float,
    xi_curve: NDArray[np.float64],
    S0: float,
    seed: int | None,
    kappa: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    alpha = H - 0.5
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    cov = _boundary_covariance(round(alpha, 12), round(dt, 12), kappa)
    chol = cholesky(cov, lower=True)
    boundary = _antithetic_normals_numpy(rng, (n_paths, n_steps, kappa + 1)) @ chol.T
    dW = boundary[:, :, 0]
    dW_perp = _antithetic_normals_numpy(rng, (n_paths, n_steps)) * math.sqrt(dt)
    dB = rho * dW + math.sqrt(1.0 - rho**2) * dW_perp

    volterra = np.zeros((n_paths, n_steps + 1), dtype=float)
    for lag in range(1, min(kappa, n_steps) + 1):
        volterra[:, lag:] += boundary[:, : n_steps + 1 - lag, lag]
    for lag in range(kappa + 1, n_steps + 1):
        weight = (_optimal_b(lag, alpha) * dt) ** alpha
        volterra[:, lag:] += weight * dW[:, : n_steps + 1 - lag]

    times = np.linspace(0.0, T, n_steps + 1)
    y_paths = math.sqrt(2.0 * H) * volterra
    variance_paths = xi_curve[np.newaxis, :] * np.exp(eta * y_paths - 0.5 * eta**2 * np.power(times, 2.0 * H))

    log_increments = np.sqrt(np.maximum(variance_paths[:, :-1], 0.0)) * dB - 0.5 * variance_paths[:, :-1] * dt
    log_spot = np.cumsum(log_increments, axis=1)
    spot_paths = np.empty_like(variance_paths)
    spot_paths[:, 0] = S0
    spot_paths[:, 1:] = S0 * np.exp(log_spot)
    return spot_paths, variance_paths


def _torch_device(device: str):
    if torch is None:
        raise RuntimeError("torch is required for non-CPU rough Bergomi simulation.")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but not available.")
        return torch.device("cuda")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS device requested but not available.")
        return torch.device("mps")
    raise ValueError("device must be one of: cpu, cuda, mps")


def _antithetic_normals_torch(n_paths: int, shape: tuple[int, ...], device, seed: int | None) -> "torch.Tensor":
    half = (n_paths + 1) // 2
    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
    base = torch.randn((half, *shape), dtype=torch.float64, device=device)
    full = torch.cat([base, -base], dim=0)
    return full[:n_paths]


def _simulate_torch(
    *,
    n_paths: int,
    n_steps: int,
    T: float,
    H: float,
    eta: float,
    rho: float,
    xi_curve: NDArray[np.float64],
    S0: float,
    seed: int | None,
    kappa: int,
    device: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    alpha = H - 0.5
    dt = T / n_steps
    dev = _torch_device(device)
    cov = _boundary_covariance(round(alpha, 12), round(dt, 12), kappa)
    chol = torch.as_tensor(cholesky(cov, lower=True), dtype=torch.float64, device=dev)
    boundary = _antithetic_normals_torch(n_paths, (n_steps, kappa + 1), dev, seed) @ chol.T
    dW = boundary[:, :, 0]
    dW_perp = _antithetic_normals_torch(n_paths, (n_steps,), dev, None if seed is None else seed + 1) * math.sqrt(dt)
    dB = rho * dW + math.sqrt(1.0 - rho**2) * dW_perp

    volterra = torch.zeros((n_paths, n_steps + 1), dtype=torch.float64, device=dev)
    for lag in range(1, min(kappa, n_steps) + 1):
        volterra[:, lag:] = volterra[:, lag:] + boundary[:, : n_steps + 1 - lag, lag]
    for lag in range(kappa + 1, n_steps + 1):
        weight = (_optimal_b(lag, alpha) * dt) ** alpha
        volterra[:, lag:] = volterra[:, lag:] + weight * dW[:, : n_steps + 1 - lag]

    times = torch.linspace(0.0, T, n_steps + 1, dtype=torch.float64, device=dev)
    xi_tensor = torch.as_tensor(xi_curve, dtype=torch.float64, device=dev)
    y_paths = math.sqrt(2.0 * H) * volterra
    variance_paths = xi_tensor.unsqueeze(0) * torch.exp(eta * y_paths - 0.5 * eta**2 * torch.pow(times, 2.0 * H))

    log_increments = torch.sqrt(torch.clamp(variance_paths[:, :-1], min=0.0)) * dB - 0.5 * variance_paths[:, :-1] * dt
    log_spot = torch.cumsum(log_increments, dim=1)
    spot_paths = torch.empty_like(variance_paths)
    spot_paths[:, 0] = S0
    spot_paths[:, 1:] = S0 * torch.exp(log_spot)
    return spot_paths.cpu().numpy(), variance_paths.cpu().numpy()


def simulate_rbergomi(
    n_paths: int,
    n_steps: int,
    T: float,
    H: float,
    eta: float,
    rho: float,
    xi0: ArrayLike,
    S0: float = 100.0,
    seed: int | None = None,
    kappa: int = 1,
    device: str = "cpu",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate rough Bergomi spot and variance paths with the hybrid BLP scheme."""

    _validate_inputs(n_paths, n_steps, T, H, eta, rho, kappa)
    if S0 <= 0:
        raise ValueError("S0 must be positive.")
    xi_curve = _resolve_xi_curve(xi0, n_steps, T)
    if device == "cpu":
        return _simulate_numpy(
            n_paths=n_paths,
            n_steps=n_steps,
            T=T,
            H=H,
            eta=eta,
            rho=rho,
            xi_curve=xi_curve,
            S0=S0,
            seed=seed,
            kappa=kappa,
        )
    return _simulate_torch(
        n_paths=n_paths,
        n_steps=n_steps,
        T=T,
        H=H,
        eta=eta,
        rho=rho,
        xi_curve=xi_curve,
        S0=S0,
        seed=seed,
        kappa=kappa,
        device=device,
    )


def pricer_rbergomi(
    payoff_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike],
    n_paths: int,
    n_steps: int,
    T: float,
    H: float,
    eta: float,
    rho: float,
    xi0: ArrayLike,
    S0: float,
    r: float = 0.0,
    device: str = "cpu",
) -> float:
    """Price a payoff under rough Bergomi by Monte Carlo."""

    spot_paths, variance_paths = simulate_rbergomi(
        n_paths=n_paths,
        n_steps=n_steps,
        T=T,
        H=H,
        eta=eta,
        rho=rho,
        xi0=xi0,
        S0=S0,
        device=device,
    )
    payoffs = np.asarray(payoff_fn(spot_paths, variance_paths), dtype=float)
    return float(np.exp(-r * T) * np.mean(payoffs))


def variance_swap_rbergomi(T: float, H: float, eta: float, xi0: ArrayLike) -> float:
    """Return the fair variance-swap strike E[T^{-1} ∫_0^T V_t dt]."""

    if T <= 0:
        raise ValueError("T must be positive.")
    curve = _resolve_xi_curve(xi0, 256, T)
    times = np.linspace(0.0, T, curve.size)
    integrated = np.trapezoid(curve, times)
    return float(integrated / T)


def _implied_vol_from_price(price: float, S0: float, strike: float, T: float, r: float = 0.0) -> float:
    discount = math.exp(-r * T)
    forward = S0 * math.exp(r * T)
    intrinsic = max(discount * (forward - strike), 0.0)
    capped_price = min(max(price, intrinsic + 1e-12), discount * forward * (1.0 - 1e-12))
    if capped_price <= intrinsic + 1e-10:
        return 1e-8

    def objective(vol: float) -> float:
        return float(
            black_scholes_price(
                forward=forward,
                strike=np.array([strike]),
                ttm=T,
                vol=np.array([vol]),
                option_type="call",
                discount_factor=discount,
            )[0]
            - capped_price
        )

    return float(brentq(objective, 1e-6, 5.0, maxiter=200))


def _model_smile(
    strikes: NDArray[np.float64],
    *,
    T: float,
    S0: float,
    H: float,
    eta: float,
    rho: float,
    xi0: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> NDArray[np.float64]:
    spot_paths, _ = simulate_rbergomi(
        n_paths=n_paths,
        n_steps=n_steps,
        T=T,
        H=H,
        eta=eta,
        rho=rho,
        xi0=xi0,
        S0=S0,
        seed=seed,
    )
    terminal_spot = spot_paths[:, -1]
    prices = np.maximum(terminal_spot[:, np.newaxis] - strikes[np.newaxis, :], 0.0).mean(axis=0)
    return np.array([_implied_vol_from_price(float(price), S0, float(strike), T) for price, strike in zip(prices, strikes, strict=True)])


def calibrate_rbergomi_to_smile(
    strikes: NDArray[np.float64],
    ivs: NDArray[np.float64],
    T: float,
    S0: float,
    initial_guess: dict | None = None,
    method: str = "differential_evolution",
) -> tuple[dict[str, float], float]:
    """Calibrate rough Bergomi parameters to a single implied-volatility smile."""

    strike_arr = np.asarray(strikes, dtype=float).reshape(-1)
    iv_arr = np.asarray(ivs, dtype=float).reshape(-1)
    if strike_arr.size == 0 or iv_arr.size == 0 or strike_arr.size != iv_arr.size:
        raise ValueError("strikes and ivs must be non-empty arrays with the same shape.")
    if np.any(strike_arr <= 0) or np.any(iv_arr <= 0):
        raise ValueError("strikes and ivs must be strictly positive.")
    if T <= 0 or S0 <= 0:
        raise ValueError("T and S0 must be positive.")

    atm_var = float(np.median(iv_arr) ** 2)
    guess = {
        "H": 0.10,
        "eta": 1.50,
        "rho": -0.70,
        "xi0": atm_var,
    }
    if initial_guess is not None:
        guess.update({key: float(value) for key, value in initial_guess.items() if key in guess})

    bounds = [(0.03, 0.49), (0.15, 3.0), (-0.999, 0.999), (1e-4, max(1.0, 4.0 * atm_var))]
    n_paths = 2500
    n_steps = max(24, int(math.ceil(96.0 * T)))
    common_seed = 1234

    def objective(params: Sequence[float]) -> float:
        H, eta, rho, xi0 = [float(value) for value in params]
        model_ivs = _model_smile(
            strike_arr,
            T=T,
            S0=S0,
            H=H,
            eta=eta,
            rho=rho,
            xi0=xi0,
            n_paths=n_paths,
            n_steps=n_steps,
            seed=common_seed,
        )
        return float(np.sqrt(np.mean((model_ivs - iv_arr) ** 2)))

    if method == "differential_evolution":
        result = differential_evolution(
            objective,
            bounds=bounds,
            seed=common_seed,
            maxiter=10,
            popsize=5,
            polish=True,
            tol=1e-3,
        )
        params = result.x
    else:
        x0 = np.array([guess["H"], guess["eta"], guess["rho"], guess["xi0"]], dtype=float)
        x0 = np.clip(x0, [lower for lower, _ in bounds], [upper for _, upper in bounds])
        h_starts = [x0[0], 0.05, 0.10, 0.15, 0.25, 0.35]
        eta_starts = [max(bounds[1][0], 0.85 * x0[1]), x0[1], min(bounds[1][1], 1.25 * x0[1])]
        candidate_starts = []
        for h_seed in h_starts:
            for eta_seed in eta_starts:
                start = x0.copy()
                start[0] = np.clip(h_seed, bounds[0][0], bounds[0][1])
                start[1] = np.clip(eta_seed, bounds[1][0], bounds[1][1])
                candidate_starts.append(start)
        best_value = float("inf")
        params = x0
        for start in candidate_starts:
            result = minimize(objective, x0=start, method=method, bounds=bounds, options={"maxiter": 120, "ftol": 1e-6})
            candidate = result.x if result.success else start
            value = objective(candidate)
            if value < best_value:
                best_value = value
                params = candidate

    fitted = {
        "H": float(params[0]),
        "eta": float(params[1]),
        "rho": float(params[2]),
        "xi0": float(params[3]),
    }
    rmse = objective(params)
    return fitted, float(rmse)
