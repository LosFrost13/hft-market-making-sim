"""Synthetic market-by-order data in LOBSTER format.

Real tick data (Nasdaq TotalView-ITCH, LOBSTER, Databento) is licensed, so
this module generates order-level event streams with the same schema as
LOBSTER message/orderbook files.  Files from LOBSTER can be dropped in
unchanged (see `lobster.py`).

Model (zero-intelligence order flow + informed traders):
  * a latent efficient price p* moves one tick up or down at Poisson times
  * limit orders arrive around p* (geometric distance in ticks), sizes in
    round lots; they never cross the book
  * cancellations: every resting order cancels at a constant rate (so the
    book is stationary); half of them target the best level on the side
    p* has moved against (quote fading); 20% are partial
  * market orders: direction follows p* - mid with an extra `informed`
    probability -> passive quotes suffer realistic adverse selection;
    a market order sweeps the book in FIFO / price priority and emits one
    execution message per resting order it hits
Message schema (LOBSTER): time [s after midnight], type (1 submit,
2 partial cancel, 3 delete, 4 visible execution), order_id, size,
price [$ x 10000], direction (+1 buy / -1 sell side of the *resting* order).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PRICE_SCALE, TICK, DataConfig, InstrumentSpec

CENT = int(round(TICK * PRICE_SCALE))     # one tick in LOBSTER price units


class _GenBook:
    def __init__(self):
        self.side = {1: {}, -1: {}}       # price -> list[[oid, size]]
        self.loc = {}                     # oid -> (side, price)
        self.live = []                    # list of oids (for random cancels)
        self.pos = {}

    def best(self, s):
        d = self.side[s]
        if not d:
            return None
        return max(d) if s == 1 else min(d)

    def add(self, oid, s, px, size):
        self.side[s].setdefault(px, []).append([oid, size])
        self.loc[oid] = (s, px)
        self.pos[oid] = len(self.live)
        self.live.append(oid)

    def _drop(self, oid):
        s, px = self.loc.pop(oid)
        q = self.side[s][px]
        for i, o in enumerate(q):
            if o[0] == oid:
                q.pop(i)
                break
        if not q:
            del self.side[s][px]
        i = self.pos.pop(oid)
        last = self.live.pop()
        if last != oid:
            self.live[i] = last
            self.pos[last] = i

    def reduce(self, oid, qty):
        s, px = self.loc[oid]
        for o in self.side[s][px]:
            if o[0] == oid:
                o[1] -= qty
                if o[1] <= 0:
                    self._drop(oid)
                return

    def size_of(self, oid):
        s, px = self.loc[oid]
        for o in self.side[s][px]:
            if o[0] == oid:
                return o[1]
        return 0

    def snapshot(self, levels):
        row = []
        asks = sorted(self.side[-1])[:levels]
        bids = sorted(self.side[1], reverse=True)[:levels]
        for i in range(levels):
            if i < len(asks):
                row += [asks[i] * CENT, sum(o[1] for o in self.side[-1][asks[i]])]
            else:
                row += [9_999_999_999, 0]
            if i < len(bids):
                row += [bids[i] * CENT, sum(o[1] for o in self.side[1][bids[i]])]
            else:
                row += [-9_999_999_999, 0]
        return row


def generate_day(spec: InstrumentSpec, day: int, cfg: DataConfig = DataConfig()):
    """Return (messages DataFrame, orderbook DataFrame, efficient price array)."""
    rng = np.random.default_rng(spec.seed * 1000 + day)
    bk = _GenBook()
    msgs, books, pstar_log = [], [], []
    next_id = [1]
    p0 = int(round(spec.p0 * (1 + rng.normal(0, 0.01)) / TICK))   # in ticks
    pstar = float(p0)
    t = cfg.session_start

    def emit(tp, oid, size, px_ticks, direction):
        msgs.append((t, tp, oid, size, px_ticks * CENT, direction))
        books.append(bk.snapshot(cfg.levels))
        pstar_log.append(pstar)

    def submit(s, px, size):
        oid = next_id[0]
        next_id[0] += 1
        bk.add(oid, s, px, size)
        emit(1, oid, size, px, s)

    # initial book: 10 levels per side
    for k in range(1, 11):
        for _ in range(rng.integers(1, 4)):
            submit(1, p0 - k, int(rng.integers(1, 6)) * 100)
            submit(-1, p0 + k, int(rng.integers(1, 6)) * 100)

    end = cfg.session_start + cfg.session_seconds
    r_lim = spec.event_rate * spec.p_limit
    r_mkt = spec.event_rate * spec.p_market
    # each resting order cancels at rate delta -> stationary book of ~80 orders
    delta = r_lim / 80.0
    while True:
        r_can = delta * len(bk.live)
        total = r_lim + r_mkt + r_can
        dt = rng.exponential(1 / total)
        t += dt
        if t >= end:
            break
        n_jump = rng.poisson(spec.jump_rate * dt)
        if n_jump:
            pstar += rng.choice([-1, 1], n_jump).sum()
        bb, ba = bk.best(1), bk.best(-1)
        mid = (bb + ba) / 2
        u = rng.random() * total
        if u < r_lim or len(bk.side[1]) < 3 or len(bk.side[-1]) < 3:
            # thin side gets replenished first
            if len(bk.side[1]) < 3:
                s = 1
            elif len(bk.side[-1]) < 3:
                s = -1
            else:
                s = 1 if rng.random() < 0.5 else -1
            d = min(rng.geometric(0.3) - 1, 15)  # 0, 1, 2 ... ticks from p*
            if s == 1:
                px = int(np.floor(pstar)) - d
                px = min(px, ba - 1)
            else:
                px = int(np.ceil(pstar)) + d
                px = max(px, bb + 1)
            submit(s, px, int(rng.integers(1, 6)) * 100)
        elif u < r_lim + r_can:
            if rng.random() < 0.5:
                s = 1 if pstar < mid else -1      # fade the side the price moved against
                lvl = bk.side[s].get(bk.best(s))
                oid = lvl[int(rng.integers(len(lvl)))][0]
            else:
                oid = bk.live[int(rng.integers(len(bk.live)))]
            s, px = bk.loc[oid]
            size = bk.size_of(oid)
            if len(bk.side[s]) <= 3 and len(bk.side[s].get(px, [])) == 1:
                continue                          # keep the book from emptying
            if rng.random() < 0.2 and size >= 200:
                q = (size // 200) * 100
                bk.reduce(oid, q)
                emit(2, oid, q, px, s)
            else:
                bk.reduce(oid, size)
                emit(3, oid, size, px, s)
        else:
            dev = pstar - mid
            p_buy = 0.5 + (spec.informed * np.sign(dev) if abs(dev) >= 0.5 else 0.0)
            aggressor = 1 if rng.random() < p_buy else -1
            remaining = int(rng.geometric(1 / (spec.mean_mkt_size / 100))) * 100
            book_side = -aggressor
            while remaining > 0 and len(bk.side[book_side]) > 3:
                px = bk.best(book_side)
                oid, size = bk.side[book_side][px][0]
                q = min(size, remaining)
                bk.reduce(oid, q)
                remaining -= q
                emit(4, oid, q, px, book_side)
    m = pd.DataFrame(msgs, columns=["time", "type", "order_id", "size", "price", "direction"])
    cols = []
    for i in range(1, cfg.levels + 1):
        cols += [f"ask_price_{i}", f"ask_size_{i}", f"bid_price_{i}", f"bid_size_{i}"]
    b = pd.DataFrame(books, columns=cols)
    return m, b, np.array(pstar_log)
