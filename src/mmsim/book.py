"""Limit order book reconstruction by event replay.

Replays LOBSTER messages in timestamp order, maintaining every price level
as a FIFO queue of (order_id, size).  Handles submissions, partial
cancellations, deletions and (partial) executions; hidden executions and
cross trades do not change displayed liquidity.  Orders that pre-date the
message file (real LOBSTER data) are represented by placeholder volume
seeded from the first order-book snapshot.

`replay()` returns per-event arrays of the reconstructed book, which every
downstream module (features, simulator) reads, and `validate()` checks the
reconstruction against the reference order-book file.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from .config import PRICE_SCALE

EMPTY_ASK, EMPTY_BID = 9_999_999_999, -9_999_999_999


class OrderBook:
    def __init__(self):
        self.levels = {1: {}, -1: {}}          # side -> price -> OrderedDict(oid -> size)
        self.where = {}                        # oid -> (side, price)
        self._ph = -1                          # placeholder ids for unknown resting volume

    # ---------------------------------------------------------------- updates
    def add(self, oid, side, price, size):
        self.levels[side].setdefault(price, OrderedDict())[oid] = size
        self.where[oid] = (side, price)

    def remove_qty(self, oid, side, price, qty):
        """Reduce an order by qty (cancel or execution). Unknown ids consume
        placeholder volume at that price (orders older than the file)."""
        if oid in self.where:
            s, p = self.where[oid]
            q = self.levels[s][p]
            q[oid] -= qty
            if q[oid] <= 0:
                del q[oid]
                del self.where[oid]
                if not q:
                    del self.levels[s][p]
            return
        q = self.levels[side].get(price)
        if not q:
            return
        for k in [k for k in q if k < 0]:
            take = min(q[k], qty)
            q[k] -= take
            qty -= take
            if q[k] <= 0:
                del q[k]
            if qty <= 0:
                break
        if not q:
            del self.levels[side][price]

    def apply(self, typ, oid, size, price, direction):
        if typ == 1:
            self.add(oid, direction, price, size)
        elif typ in (2, 3, 4):
            self.remove_qty(oid, direction, price, size)
        # 5 hidden execution, 6 cross trade: no displayed change; 7 halt: caller stops

    def seed(self, snapshot_row: np.ndarray, levels: int):
        for i in range(levels):
            ap, asz, bp, bsz = snapshot_row[4 * i:4 * i + 4]
            if asz > 0 and ap != EMPTY_ASK:
                self.add(self._ph, -1, int(ap), int(asz))
                self._ph -= 1
            if bsz > 0 and bp != EMPTY_BID:
                self.add(self._ph, 1, int(bp), int(bsz))
                self._ph -= 1

    # ---------------------------------------------------------------- queries
    def best(self, side):
        lv = self.levels[side]
        if not lv:
            return None
        return max(lv) if side == 1 else min(lv)

    def depth(self, side, price):
        q = self.levels[side].get(price)
        return sum(q.values()) if q else 0

    def snapshot(self, n):
        asks = sorted(self.levels[-1])[:n]
        bids = sorted(self.levels[1], reverse=True)[:n]
        row = []
        for i in range(n):
            row += ([asks[i], sum(self.levels[-1][asks[i]].values())] if i < len(asks) else [EMPTY_ASK, 0])
            row += ([bids[i], sum(self.levels[1][bids[i]].values())] if i < len(bids) else [EMPTY_BID, 0])
        return row


def replay(messages: pd.DataFrame, levels: int = 5, seed_snapshot=None) -> pd.DataFrame:
    """Replay a day and return one row per message with the reconstructed
    top-`levels` book (LOBSTER column layout) plus the message fields."""
    bk = OrderBook()
    if seed_snapshot is not None:
        bk.seed(seed_snapshot, levels)
    rows = []
    M = messages[["type", "order_id", "size", "price", "direction"]].to_numpy()
    for typ, oid, size, price, direction in M:
        if typ == 7:
            break
        bk.apply(int(typ), int(oid), int(size), int(price), int(direction))
        rows.append(bk.snapshot(levels))
    cols = []
    for i in range(1, levels + 1):
        cols += [f"ask_price_{i}", f"ask_size_{i}", f"bid_price_{i}", f"bid_size_{i}"]
    out = pd.DataFrame(rows, columns=cols)
    out.insert(0, "time", messages["time"].to_numpy()[:len(out)])
    for c in ["type", "order_id", "size", "price", "direction"]:
        out[c] = messages[c].to_numpy()[:len(out)]
    return out


def validate(reconstructed: pd.DataFrame, reference: pd.DataFrame, levels: int = 5) -> dict:
    """Compare reconstructed top-of-book (and full depth) with the reference
    order-book file, event by event."""
    n = min(len(reconstructed), len(reference))
    cols = [c for c in reference.columns]
    a = reconstructed[cols].to_numpy()[:n]
    b = reference[cols].to_numpy()[:n]
    top = ["ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1"]
    ti = [cols.index(c) for c in top]
    return {"events": int(n),
            "top_of_book_match_rate": float((a[:, ti] == b[:, ti]).all(axis=1).mean()),
            "full_depth_match_rate": float((a == b).all(axis=1).mean())}


def to_dollars(px):
    return np.asarray(px) / PRICE_SCALE
