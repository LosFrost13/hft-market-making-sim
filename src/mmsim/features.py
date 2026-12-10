"""Microstructure features, computed per event from the reconstructed book.
Every feature at event n uses only events <= n."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PRICE_SCALE, TICK

FEATURES = [
    "spread_ticks", "microprice_dev", "imb_l1", "imb_l3", "imb_l5",
    "ofi_10", "ofi_50", "ofi_100", "trade_imb_50", "trade_imb_200",
    "cancel_rate_100", "intensity_100", "realized_vol_100", "slope_bid", "slope_ask",
    "log_q_bid", "log_q_ask", "mom_10", "mom_50", "mom_100", "time_since_trade", "last_trade_sign",
]


def clean_price(x: pd.Series) -> np.ndarray:
    """Dollar prices with empty-side sentinels (LOBSTER +-9999999999) filled."""
    v = x.to_numpy().astype(float)
    v[np.abs(v) >= 9_999_999_999] = np.nan
    return pd.Series(v / PRICE_SCALE).ffill().bfill().to_numpy()


def book_arrays(r: pd.DataFrame):
    ap = clean_price(r["ask_price_1"])
    bp = clean_price(r["bid_price_1"])
    aq = r["ask_size_1"].to_numpy().astype(float)
    bq = r["bid_size_1"].to_numpy().astype(float)
    return ap, bp, aq, bq


def compute_features(r: pd.DataFrame) -> pd.DataFrame:
    ap, bp, aq, bq = book_arrays(r)
    mid = (ap + bp) / 2
    f = pd.DataFrame(index=r.index)
    f["mid"] = mid
    f["time"] = r["time"].to_numpy()
    f["spread_ticks"] = (ap - bp) / TICK
    micro = (ap * bq + bp * aq) / (aq + bq)
    f["microprice_dev"] = (micro - mid) / TICK
    f["imb_l1"] = (bq - aq) / (bq + aq)
    for L in (3, 5):
        b = sum(r[f"bid_size_{i}"].to_numpy() for i in range(1, L + 1)).astype(float)
        a = sum(r[f"ask_size_{i}"].to_numpy() for i in range(1, L + 1)).astype(float)
        f[f"imb_l{L}"] = (b - a) / (b + a)
    # order-flow imbalance (Cont, Kukanov & Stoikov 2014)
    pb, pa = np.r_[bp[0], bp[:-1]], np.r_[ap[0], ap[:-1]]
    qb0, qa0 = np.r_[bq[0], bq[:-1]], np.r_[aq[0], aq[:-1]]
    e = (bp >= pb) * bq - (bp <= pb) * qb0 - (ap <= pa) * aq + (ap >= pa) * qa0
    depth = pd.Series((aq + bq) / 2).rolling(500, min_periods=1).mean().to_numpy()
    es = pd.Series(e)
    for w in (10, 50, 100):
        f[f"ofi_{w}"] = es.rolling(w, min_periods=1).sum().to_numpy() / depth
    typ = r["type"].to_numpy()
    is_trade = typ == 4
    aggr = np.where(is_trade, -r["direction"].to_numpy() * r["size"].to_numpy(), 0.0)
    vol = np.where(is_trade, r["size"].to_numpy(), 0.0)
    for w in (50, 200):
        f[f"trade_imb_{w}"] = (pd.Series(aggr).rolling(w, min_periods=1).sum()
                               / pd.Series(vol).rolling(w, min_periods=1).sum().replace(0, np.nan)).fillna(0).to_numpy()
    f["cancel_rate_100"] = pd.Series(np.isin(typ, (2, 3)).astype(float)).rolling(100, min_periods=1).mean().to_numpy()
    t = f["time"].to_numpy()
    f["intensity_100"] = 100 / np.maximum(t - np.r_[np.full(100, t[0]), t[:-100]], 1e-3)
    dmid = np.diff(mid, prepend=mid[0]) / TICK
    f["realized_vol_100"] = pd.Series(dmid).rolling(100, min_periods=10).std().fillna(0).to_numpy()
    span_b = (bp - clean_price(r["bid_price_5"])) / TICK
    span_a = (clean_price(r["ask_price_5"]) - ap) / TICK
    db = sum(r[f"bid_size_{i}"].to_numpy() for i in range(1, 6))
    da = sum(r[f"ask_size_{i}"].to_numpy() for i in range(1, 6))
    f["slope_bid"] = np.log1p(db / np.maximum(span_b, 1))
    f["slope_ask"] = np.log1p(da / np.maximum(span_a, 1))
    f["log_q_bid"] = np.log1p(bq)
    f["log_q_ask"] = np.log1p(aq)
    for w in (10, 50, 100):
        f[f"mom_{w}"] = (mid - np.r_[np.full(w, mid[0]), mid[:-w]]) / TICK
    last_t = pd.Series(np.where(is_trade, t, np.nan)).ffill().fillna(t[0]).to_numpy()
    f["time_since_trade"] = np.log1p(t - last_t)
    f["last_trade_sign"] = pd.Series(np.where(is_trade, np.sign(aggr), np.nan)).ffill().fillna(0).to_numpy()
    feats = [c for c in f.columns if c != "mid"]
    f[feats] = f[feats].astype(np.float32)          # halves memory on real (million-event) days
    return f


def labels(mid: np.ndarray, h: int) -> np.ndarray:
    """-1 / 0 / +1 mid-price move over the next h events (NaN at the end)."""
    fut = np.r_[mid[h:], np.full(h, np.nan)]
    d = fut - mid
    out = np.sign(np.round(d / TICK * 2))       # half-tick moves count (mid can move by 0.5 tick)
    out[np.isnan(fut)] = np.nan
    return out
