"""Event data access: synthetic LOBSTER-format days (cached) or real LOBSTER files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, INSTRUMENTS, DataConfig


def load_day(symbol: str, day: int, cfg: DataConfig = DataConfig()):
    """Return (messages, orderbook, efficient_price or None) for one day."""
    d = DATA_DIR / "events"
    d.mkdir(parents=True, exist_ok=True)
    mf, bf, pf = (d / f"{symbol}_day{day:02d}_{k}.parquet" for k in ("message", "orderbook", "pstar"))
    if mf.exists() and bf.exists():
        p = pd.read_parquet(pf)["pstar"].to_numpy() if pf.exists() else None
        return pd.read_parquet(mf), pd.read_parquet(bf), p
    spec = {s.symbol: s for s in INSTRUMENTS}.get(symbol)
    if spec is None:
        raise FileNotFoundError(f"no cached data for {symbol}; use lobster.load_lobster for real files")
    from .generator import generate_day
    m, b, p = generate_day(spec, day, cfg)
    m.to_parquet(mf)
    b.to_parquet(bf)
    pd.DataFrame({"pstar": p}).to_parquet(pf)
    return m, b, p
