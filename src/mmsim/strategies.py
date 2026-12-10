"""Quoting policies.  Each returns desired (bid, ask) prices in dollars (or
None for a side) given what the strategy has *observed* (delayed market
data) and its own inventory.

  fixed            quote mid -/+ a fixed half-spread (0.5 tick = join the touch)
  vol_adjusted     half-spread = max(0.5 tick, c x short-horizon volatility)
  avellaneda       Avellaneda-Stoikov (2008):
                       r = s - q * gamma * sigma^2 * (T - t)
                       delta = gamma * sigma^2 * (T - t) + (2/gamma) ln(1 + gamma/k)
                       bid = r - delta/2,  ask = r + delta/2
                   with sigma^2 in $^2/s, T - t in seconds (rolling horizon),
                   k in 1/$ from the fill-intensity fit lambda(d) = A exp(-k d),
                   gamma in 1/$ (per share).
  avellaneda_ml    as above, with the mid replaced by mid + E[mid move] from
                   the LightGBM forecast (skews both quotes toward the
                   predicted direction to reduce adverse selection)
All prices are rounded outward to the tick and made post-only eligible
(a bid never at or above the best ask, an ask never at or below the best bid).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import TICK, StrategyConfig

STRATEGIES = ["fixed", "vol_adjusted", "avellaneda", "avellaneda_ml"]


@dataclass
class Obs:
    t: float
    bid: float
    ask: float
    mid: float
    sigma2: float          # $^2 per second
    sigma_short: float     # $ over ~1 second
    inventory: int
    pred_move: float       # expected mid move ($) over the forecast horizon
    time_left: float


def _round(bid, ask, o: Obs):
    b = math.floor(bid / TICK + 1e-9) * TICK
    a = math.ceil(ask / TICK - 1e-9) * TICK
    b = min(b, o.ask - TICK)
    a = max(a, o.bid + TICK)
    if a - b < TICK - 1e-9:
        a = b + TICK
    return round(b, 2), round(a, 2)


class Policy:
    def __init__(self, name: str, cfg: StrategyConfig, k: float, gamma: float | None = None):
        self.name, self.cfg, self.k = name, cfg, k
        self.gamma = gamma if gamma is not None else cfg.gamma

    def quotes(self, o: Obs):
        c = self.cfg
        if self.name == "fixed":
            h = c.fixed_half_spread_ticks * TICK
            return _round(o.mid - h, o.mid + h, o)
        if self.name == "vol_adjusted":
            h = max(0.5 * TICK, c.vol_mult * o.sigma_short)
            return _round(o.mid - h, o.mid + h, o)
        s = o.mid + (c.ml_skew_mult * o.pred_move if self.name == "avellaneda_ml" else 0.0)
        tau = min(c.horizon_s, max(o.time_left, 1.0))
        g = self.gamma
        r = s - o.inventory * g * o.sigma2 * tau
        delta = g * o.sigma2 * tau + (2 / g) * math.log(1 + g / self.k)
        return _round(r - delta / 2, r + delta / 2, o)
