"""Calibration of the Avellaneda-Stoikov inputs on training days.

Fill intensity: lambda(delta) = A exp(-k delta), the rate at which market
orders reach a quote placed delta dollars from the mid.  For every market
order (all executions with the same timestamp and side) we record how far
from the prevailing mid it swept, then regress log lambda(delta) on delta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PRICE_SCALE, TICK
from .features import clean_price


def sweep_depths(messages: pd.DataFrame, recon: pd.DataFrame) -> np.ndarray:
    mid = (clean_price(recon["ask_price_1"]) + clean_price(recon["bid_price_1"])) / 2
    mid_before = np.r_[mid[0], mid[:-1]]
    ex = messages["type"].to_numpy() == 4
    df = pd.DataFrame({"time": messages["time"], "dir": messages["direction"],
                       "price": messages["price"] / PRICE_SCALE, "mid0": mid_before})[ex]
    g = df.groupby(["time", "dir"], sort=False)
    first_mid = g["mid0"].first()
    worst = g["price"].agg(lambda p: p.min() if p.name[1] == 1 else p.max())
    return np.abs(worst.to_numpy() - first_mid.to_numpy())


def fit_intensity(depths: np.ndarray, seconds: float):
    grid = np.arange(0.5, 6.0, 0.5) * TICK
    lam = np.array([(depths >= d - 1e-9).sum() / seconds for d in grid])
    ok = lam > 0
    slope, intercept = np.polyfit(grid[ok], np.log(lam[ok]), 1)
    return {"A": float(np.exp(intercept)), "k": float(-slope), "grid": grid, "lambda": lam}
