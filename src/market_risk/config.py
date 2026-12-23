"""Read and validate config.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

HISTORICAL = "Historical"
PARAMETRIC = "Parametric"
MONTE_CARLO = "Monte Carlo"
MONTE_CARLO_EWMA = "Monte Carlo EWMA"
MODELS = (HISTORICAL, PARAMETRIC, MONTE_CARLO, MONTE_CARLO_EWMA)


@dataclass(frozen=True)
class Position:
    """A foreign currency balance or a European option on a foreign currency."""

    name: str
    kind: str  # "spot", "call" or "put"
    currency: str
    notional: float  # in foreign currency, negative = borrowed or sold
    moneyness: float | None = None  # strike / spot
    maturity: float | None = None  # in years

    def __post_init__(self) -> None:
        if self.kind not in ("spot", "call", "put"):
            raise ValueError(f"{self.name}: kind must be spot, call or put, got {self.kind!r}")
        if self.notional == 0:
            raise ValueError(f"{self.name}: notional must not be zero")
        if self.is_option and not (self.moneyness and self.moneyness > 0):
            raise ValueError(f"{self.name}: an option needs a positive moneyness")
        if self.is_option and not (self.maturity and self.maturity > 0):
            raise ValueError(f"{self.name}: an option needs a positive maturity")

    @property
    def is_option(self) -> bool:
        return self.kind != "spot"


@dataclass(frozen=True)
class ModelSettings:
    """Parameters of the risk models."""

    window: int
    option_vol_window: int
    trading_days: int
    ewma_lambda: float
    simulations: int
    pricing_simulations: int
    seed: int
    var_levels: tuple[float, ...]
    test_significance: float
    stress_vol_shock: float

    def __post_init__(self) -> None:
        if not 2 <= self.option_vol_window <= self.window:
            raise ValueError("option_vol_window must be between 2 and window")
        if not 0 < self.ewma_lambda < 1:
            raise ValueError("ewma_lambda must be between 0 and 1")
        for name in ("simulations", "pricing_simulations"):
            if getattr(self, name) < 2 or getattr(self, name) % 2:
                raise ValueError(f"{name} must be a positive even number (antithetic pairs)")
        if not self.var_levels or not all(0.5 < level < 1 for level in self.var_levels):
            raise ValueError("var_levels must be between 0.5 and 1, for example 0.99")
        if not 0 < self.test_significance < 1:
            raise ValueError("test_significance must be between 0 and 1")


@dataclass(frozen=True)
class Config:
    """Everything read from config.toml."""

    data_file: Path
    start: str
    currencies: tuple[str, ...]
    output_dir: Path
    model: ModelSettings
    positions: tuple[Position, ...]
    limit_model: str
    limit_level: float
    sensitivity_windows: tuple[int, ...]


def load_config(path: Path) -> Config:
    """Read the configuration. Relative paths start from the folder of the file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    root = path.resolve().parent
    model = dict(raw["model"])
    model["var_levels"] = tuple(model["var_levels"])
    currencies = tuple(raw["data"]["currencies"])
    positions = tuple(Position(**item) for item in raw["positions"])
    unknown = {position.currency for position in positions} - set(currencies)
    if unknown:
        raise ValueError(f"No market data configured for: {', '.join(sorted(unknown))}")
    limit = raw["limit"]
    if limit["model"] not in MODELS:
        raise ValueError(f"limit model must be one of {MODELS}, got {limit['model']!r}")
    if limit["level"] not in model["var_levels"]:
        raise ValueError("limit level must be one of var_levels")
    return Config(
        data_file=root / raw["data"]["file"],
        start=raw["data"]["start"],
        currencies=currencies,
        output_dir=root / raw["output"]["directory"],
        model=ModelSettings(**model),
        positions=positions,
        limit_model=limit["model"],
        limit_level=limit["level"],
        sensitivity_windows=tuple(raw["sensitivity"]["windows"]),
    )
