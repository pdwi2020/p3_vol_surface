"""Typed configuration helpers for P3."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: Path = Path("data")
    lake_dir: Path | None = None
    cache_dir: Path = Path(".cache")
    results_dir: Path = Path("results")
    fixture_dir: Path = Path("data/fixtures")
    alpha_trace_dir: Path = Path("docs/alpha_engine_trace")


class MarketConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    underlier: str = "SPY"
    risk_free_rate: float = 0.0
    dividend_yield: float = 0.0
    live_history_period: str = "6mo"
    max_snapshot_expiries: int = 6


class QuoteFilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_relative_spread: float = Field(default=0.5, gt=0)
    min_dte: int = Field(default=7, ge=1)
    max_dte: int = Field(default=730, ge=7)
    vega_floor: float = Field(default=1e-6, ge=0)

    @model_validator(mode="after")
    def _ordered_maturities(self):
        if self.max_dte < self.min_dte:
            raise ValueError("max_dte must be at least min_dte")
        return self


class GridConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenors_days: list[int] = Field(default_factory=lambda: [21, 42, 63, 84])
    log_moneyness: list[float] = Field(
        default_factory=lambda: [-0.25, -0.18, -0.12, -0.06, 0.0, 0.06, 0.12, 0.18, 0.25]
    )


class SSVIInitParamsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    rho: float = Field(default=-0.4, gt=-1.0, lt=1.0)
    eta: float = Field(default=0.8, gt=0.0)
    gamma: float = Field(default=0.25, gt=0.0, lt=0.5)
    lambda_: float = Field(default=1.0, alias="lambda", gt=0.0)


class CalibrationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_method: Literal["svi", "ssvi"] = "svi"
    weighting: Literal["vega", "inverse_spread"] = "vega"
    spread_floor: float = Field(default=1e-6, gt=0)
    phi_form: Literal["power_law", "heston_like"] = "power_law"
    ssvi_init_params: SSVIInitParamsConfig = Field(default_factory=SSVIInitParamsConfig)
    min_quotes_per_smile: int = Field(default=7, ge=5)
    optimizer: str = "SLSQP"
    maxiter: int = Field(default=200, ge=10)
    bounds: dict[str, list[float]] = Field(
        default_factory=lambda: {
            "a": [0.0001, 0.25],
            "b": [0.001, 2.0],
            "rho": [-0.999, 0.999],
            "m": [-1.0, 1.0],
            "sigma": [0.01, 1.0],
        }
    )


class ForecastConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_days: int = Field(default=1, ge=1)
    lookback_days: int = Field(default=20, ge=5)
    n_pcs: int = Field(default=3, ge=1)
    train_fraction: float = Field(default=0.7, gt=0.5, lt=0.95)
    mlp_hidden_layer_sizes: list[int] = Field(default_factory=lambda: [24, 12])
    mlp_max_iter: int = Field(default=1200, ge=100)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    var_swap_tenor_days: int = Field(default=21, ge=5)


class SimulationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    synthetic_n_dates: int = Field(default=80, ge=20)
    synthetic_start_date: date = date(2024, 1, 2)


class P3Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str = "real_snapshot"
    data_mode: Literal["synthetic_fixture", "snapshot_cache"] = "snapshot_cache"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    market: MarketConfig = Field(default_factory=MarketConfig)
    quote_filters: QuoteFilterConfig = Field(default_factory=QuoteFilterConfig)
    grid: GridConfig = Field(default_factory=GridConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> "P3Config":
        for field, variable in (("data_dir", "P3_DATA_DIR"),
                                ("lake_dir", "P3_LAKE_DIR"),
                                ("cache_dir", "P3_CACHE_DIR")):
            configured = os.environ.get(variable)
            if configured:
                setattr(self.paths, field, Path(configured))
        self.paths.data_dir = resolve_path(self.paths.data_dir)
        if self.paths.lake_dir is not None:
            self.paths.lake_dir = resolve_path(self.paths.lake_dir)
        self.paths.cache_dir = resolve_path(self.paths.cache_dir)
        self.paths.results_dir = resolve_path(self.paths.results_dir)
        self.paths.fixture_dir = resolve_path(self.paths.fixture_dir)
        self.paths.alpha_trace_dir = resolve_path(self.paths.alpha_trace_dir)
        self.market.underlier = self.market.underlier.upper()
        self.data_mode = self.data_mode.lower()
        return self

    def results_path(self, *parts: str) -> Path:
        return self.paths.results_dir.joinpath(self.run_name, *parts)

    def alpha_trace_path(self, *parts: str) -> Path:
        return self.paths.alpha_trace_dir.joinpath(self.run_name, *parts)

    def rates_file(self) -> Path:
        """Treasury curve input, under data_dir/real like the other real inputs."""
        override = os.environ.get("P3_RATES_FILE")
        if override:
            return resolve_path(override)
        return self.paths.data_dir / "real" / "treasury_curve.parquet"

    def fixture_file(self) -> Path:
        return self.paths.fixture_dir / "synthetic_option_panel.csv"


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def default_config_path() -> Path:
    return REPO_ROOT / "configs" / "p3_config.yaml"


def load_config(path: str | Path | None = None) -> P3Config:
    config_path = resolve_path(path) if path is not None else default_config_path()
    if path is not None and not config_path.is_file():
        raise FileNotFoundError(f"Missing configuration: {config_path}")
    raw: dict[str, Any] = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text()) or {}
    return P3Config.model_validate(raw)


def ensure_run_directories(config: P3Config) -> Path:
    run_dir = config.results_path()
    run_dir.mkdir(parents=True, exist_ok=True)
    config.paths.cache_dir.mkdir(parents=True, exist_ok=True)
    config.paths.alpha_trace_dir.mkdir(parents=True, exist_ok=True)
    config.alpha_trace_path().mkdir(parents=True, exist_ok=True)
    return run_dir
