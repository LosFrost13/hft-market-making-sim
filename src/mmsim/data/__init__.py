"""Event data access: synthetic LOBSTER-format days (cached) or real LOBSTER files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, INSTRUMENTS, REAL_DATES, DataConfig


def load_day(symbol: str, day: int, cfg: DataConfig = DataConfig()):
    """Return (messages, orderbook, efficient_price or None) for one day."""
    if cfg.source == "real":
        from .lobster import load_lobster
        date = REAL_DATES[day]
        # files hold 10:00-12:00 (scripts/fetch_itch.sh); the session may use the first part
        base = DATA_DIR / "real" / f"{symbol}_{date}_36000_43200"
        cache = DATA_DIR / "real" / f"{symbol}_{date}.parquet"
        if cache.exists():
            m = pd.read_parquet(cache)
            b = pd.read_parquet(cache.with_suffix(".book.parquet"))
            return m, b, None
        m, b, _ = load_lobster(f"{base}_message_{cfg.levels}.csv", f"{base}_orderbook_{cfg.levels}.csv", cfg.levels)
        keep = (m["time"] < cfg.session_start + cfg.session_seconds).to_numpy()
        m, b = m[keep].reset_index(drop=True), b[keep].reset_index(drop=True)
        m.to_parquet(cache)
        b.to_parquet(cache.with_suffix(".book.parquet"))
        return m, b, None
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
