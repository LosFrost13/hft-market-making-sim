"""P&L attribution and execution-quality metrics.

Non-overlapping decomposition (sums exactly to cash + inventory x final mid):
  spread capture   maker fills:  side x qty x (prevailing mid before the fill - price)
  maker rebates    maker fills:  rebate x qty
  adverse selection maker fills: side x qty x (mid_{t+tau} - mid_at_fill)
  inventory P&L    all fills:    side x qty x (mid_close - mid_{t+tau})
                   (+ the short-horizon move after taker fills)
  hedging & fees   taker fills (inventory flattening / kill switch):
                   side x qty x (mid - price) - taker fees
with tau = 1 second by default (the markout horizon).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TICK


def mid_at(times: np.ndarray, T: np.ndarray, mid: np.ndarray) -> np.ndarray:
    i = np.searchsorted(T, times, side="right") - 1
    return mid[np.clip(i, 0, len(mid) - 1)]


def attribute(fills: pd.DataFrame, T: np.ndarray, mid: np.ndarray, end_mid: float, tau: float = 1.0) -> dict:
    if len(fills) == 0:
        return {k: 0.0 for k in ["spread_capture", "maker_rebates", "adverse_selection", "inventory_pnl",
                                 "hedging_and_fees", "net_pnl"]}
    s, q, p = fills["side"].to_numpy(), fills["qty"].to_numpy(), fills["price"].to_numpy()
    m0 = fills["mid"].to_numpy()
    m1 = mid_at(fills["time"].to_numpy() + tau, T, mid)
    fee = fills["fee"].to_numpy()
    mk = (fills["liquidity"] == "M").to_numpy()
    sc = s * q * (m0 - p)
    adv = s * q * (m1 - m0)
    inv = s * q * (end_mid - m1)
    out = {
        "spread_capture": float(sc[mk].sum()),
        "maker_rebates": float(fee[mk].sum()),
        "adverse_selection": float(adv[mk].sum()),
        "inventory_pnl": float(inv.sum() + adv[~mk].sum()),
        "hedging_and_fees": float(sc[~mk].sum() + fee[~mk].sum()),
    }
    out["net_pnl"] = sum(out.values())
    out["cash_check"] = float((-s * q * p + fee).sum() + (s * q).sum() * end_mid)
    return out


def markouts(fills: pd.DataFrame, T, mid, horizons=(0.1, 1.0, 5.0, 30.0)) -> dict:
    f = fills[fills["liquidity"] == "M"]
    if len(f) == 0:
        return {f"markout_{h}s_ticks": np.nan for h in horizons}
    out = {}
    for h in horizons:
        mh = mid_at(f["time"].to_numpy() + h, T, mid)
        out[f"markout_{h}s_ticks"] = float((f["side"] * (mh - f["price"]) * f["qty"]).sum() / f["qty"].sum() / TICK)
    return out


def day_metrics(res, T, mid, tau=1.0) -> dict:
    f = res.fills
    att = attribute(f, T, mid, res.end_mid, tau)
    mk = f[f["liquidity"] == "M"] if len(f) else f
    maker_qty = float(mk["qty"].sum()) if len(mk) else 0.0
    inv = res.inventory["position"]
    mtm = res.inventory["mtm"]
    out = {
        **att,
        "n_fills": int(len(f)), "maker_qty": maker_qty,
        "fill_ratio": maker_qty / res.submitted_qty if res.submitted_qty else np.nan,
        "quote_to_trade": res.oms.n_msgs / max(len(f), 1),
        "realised_spread_ticks": (att["spread_capture"] + att["adverse_selection"]) / maker_qty / TICK if maker_qty else np.nan,
        "pnl_per_fill": att["net_pnl"] / max(len(f), 1),
        "inv_std": float(inv.std()), "inv_mean_abs": float(inv.abs().mean()),
        "inv_p99_abs": float(inv.abs().quantile(0.99)) if len(inv) else 0.0,
        "end_position": int(res.oms.position),
        "intraday_max_dd": float((mtm - mtm.cummax()).min()) if len(mtm) else 0.0,
        "n_rejects": len(res.oms.rejects), "killed": bool(res.oms.killed),
        **markouts(f, T, mid),
    }
    out["impossible_fills"] = impossible_fills(res)
    # strategy view vs exchange ledger
    ex_pos = int((f["side"] * f["qty"]).sum()) if len(f) else 0
    ex_cash = float((-f["side"] * f["qty"] * f["price"] + f["fee"]).sum()) if len(f) else 0.0
    out["reconciled"] = bool(ex_pos == res.oms.position and abs(ex_cash - res.oms.cash) < 1e-6
                             and abs(att.get("cash_check", 0) - att["net_pnl"]) < 1e-6)
    return out


def impossible_fills(res) -> int:
    """Count fills that could not have happened: maker fills away from the
    order's limit price, taker fills through the limit, or cumulative fills
    above the order quantity."""
    bad = 0
    f = res.fills
    if len(f) == 0:
        return 0
    orders = res.oms.orders
    for oid, g in f.groupby("oid"):
        o = orders[oid]
        if g["qty"].sum() > o.qty:
            bad += 1
        for r in g.itertuples():
            if r.liquidity == "M" and abs(r.price - o.price) > 1e-9:
                bad += 1
            if r.liquidity == "T" and ((o.side == 1 and r.price > o.price + 1e-9) or
                                       (o.side == -1 and r.price < o.price - 1e-9)):
                bad += 1
    return bad
