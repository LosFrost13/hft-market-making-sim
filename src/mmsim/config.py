"""Configuration for the market-making simulator (QFI Project 03)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

TICK = 0.01
PRICE_SCALE = 10_000          # LOBSTER stores prices as dollars x 10000


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    p0: float
    event_rate: float          # market events per second
    jump_rate: float           # efficient-price tick moves per second
    p_limit: float
    p_cancel: float
    p_market: float
    informed: float            # extra probability a market order follows the efficient price
    mean_mkt_size: int
    seed: int


INSTRUMENTS = [
    InstrumentSpec("SYNA", 100.0, 6.0, 0.15, 0.55, 0.35, 0.10, 0.30, 200, 11),
    InstrumentSpec("SYNB", 40.0, 4.0, 0.10, 0.55, 0.36, 0.09, 0.35, 150, 23),
]


@dataclass(frozen=True)
class DataConfig:
    n_days: int = 16
    session_start: float = 34_200.0     # 09:30:00, seconds after midnight
    session_seconds: float = 7_200.0    # 2 hours of continuous trading per day
    levels: int = 5
    train_days: tuple = (0, 1, 2, 3, 4, 5, 6, 7)
    valid_days: tuple = (8, 9)
    test_days: tuple = (10, 11, 12, 13, 14, 15)


@dataclass(frozen=True)
class FeeConfig:
    maker_rebate: float = 0.0020        # $/share received when providing liquidity
    taker_fee: float = 0.0030           # $/share paid when removing liquidity


@dataclass(frozen=True)
class RiskConfig:
    max_inventory: int = 1_000          # +- shares, including working orders
    order_size: int = 100
    max_order_size: int = 500
    price_collar_ticks: int = 20        # reject orders priced > 20 ticks from mid
    max_outstanding: int = 4
    max_msgs_per_sec: int = 50
    daily_loss_limit: float = 5_000.0
    stale_feed_ms: float = 2_000.0      # no market data for this long -> stop quoting


@dataclass(frozen=True)
class StrategyConfig:
    requote_min_ms: float = 100.0       # minimum time between quote updates per side
    fixed_half_spread_ticks: float = 0.5   # 0.5 tick around mid = join the touch
    vol_window_events: int = 200
    vol_mult: float = 1.5
    gamma: float = 0.1                  # Avellaneda-Stoikov risk aversion (per $)
    horizon_s: float = 300.0            # rolling inventory horizon T - t (seconds)
    ml_skew_mult: float = 1.0
    flatten_at_close: bool = True


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    latencies_ms: tuple = (0.1, 1.0, 5.0, 10.0, 50.0)
    base_latency_ms: float = 1.0
    horizons: tuple = (10, 50, 100)
    markout_s: float = 1.0
