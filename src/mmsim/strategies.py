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
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .config import TICK, StrategyConfig

STRATEGIES = ["fixed", "vol_adjusted", "avellaneda", "avellaneda_ml"]
# QuotingPolicy (abstract) -> FixedSpreadPolicy, VolAdjustedPolicy, AvellanedaStoikovPolicy
#                                                                    -> AvellanedaStoikovMLPolicy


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


class QuotingPolicy(ABC):
    """Base class for quoting strategies: given what the strategy has observed, return the
    desired (bid, ask) in dollars, or None for a side."""

    name = ""

    def __init__(self, cfg: StrategyConfig, k: float, gamma: float | None = None):
        self.cfg, self.k = cfg, k
        self.gamma = gamma if gamma is not None else cfg.gamma

    @abstractmethod
    def quotes(self, o: Obs) -> tuple:
        ...

    def __repr__(self):
        return f"{type(self).__name__}(gamma={self.gamma}, k={self.k:.0f})"


class FixedSpreadPolicy(QuotingPolicy):
    """Quote mid -/+ a fixed half-spread (0.5 tick = join the touch)."""
    name = "fixed"

    def quotes(self, o):
        h = self.cfg.fixed_half_spread_ticks * TICK
        return _round(o.mid - h, o.mid + h, o)


class VolAdjustedPolicy(QuotingPolicy):
    """Half-spread widens with short-horizon volatility."""
    name = "vol_adjusted"

    def quotes(self, o):
        h = max(0.5 * TICK, self.cfg.vol_mult * o.sigma_short)
        return _round(o.mid - h, o.mid + h, o)


class AvellanedaStoikovPolicy(QuotingPolicy):
    """Inventory-aware quotes around the reservation price r = s - q*gamma*sigma^2*(T-t)."""
    name = "avellaneda"

    def reference_price(self, o: Obs) -> float:
        return o.mid

    def quotes(self, o):
        s = self.reference_price(o)
        tau = min(self.cfg.horizon_s, max(o.time_left, 1.0))
        g = self.gamma
        r = s - o.inventory * g * o.sigma2 * tau
        delta = g * o.sigma2 * tau + (2 / g) * math.log(1 + g / self.k)
        return _round(r - delta / 2, r + delta / 2, o)


class AvellanedaStoikovMLPolicy(AvellanedaStoikovPolicy):
    """Avellaneda-Stoikov with the mid shifted by the ML forecast of the next mid move."""
    name = "avellaneda_ml"

    def reference_price(self, o: Obs) -> float:
        return o.mid + self.cfg.ml_skew_mult * o.pred_move


POLICIES = {cls.name: cls for cls in
            [FixedSpreadPolicy, VolAdjustedPolicy, AvellanedaStoikovPolicy, AvellanedaStoikovMLPolicy]}


def Policy(name: str, cfg: StrategyConfig, k: float, gamma: float | None = None) -> QuotingPolicy:
    """Factory: build the quoting policy registered under `name`."""
    try:
        return POLICIES[name](cfg, k, gamma)
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(POLICIES)}") from None
