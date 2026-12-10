"""Order management system with pre-trade risk controls.

Order life cycle (anything else raises InvalidTransition):

    PENDING_NEW --ack--> NEW --fill--> PARTIALLY_FILLED --fill--> FILLED
         |                |                 |
         |                +--cancel req--> PENDING_CANCEL --ack--> CANCELLED
         +--reject--> REJECTED              (a fill may still arrive while
                                             PENDING_CANCEL: cancel/fill race)

Cash and inventory change ONLY on fill reports from the exchange, never on
intended orders.  Pre-trade checks run before anything is sent.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .config import RiskConfig

TRANSITIONS = {
    "PENDING_NEW": {"NEW", "REJECTED", "PARTIALLY_FILLED", "FILLED", "CANCELLED"},
    "NEW": {"PARTIALLY_FILLED", "FILLED", "PENDING_CANCEL", "CANCELLED"},
    "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "FILLED", "PENDING_CANCEL", "CANCELLED"},
    "PENDING_CANCEL": {"CANCELLED", "PARTIALLY_FILLED", "FILLED", "PENDING_CANCEL"},
    "FILLED": set(), "CANCELLED": set(), "REJECTED": set(),
}
LIVE = {"PENDING_NEW", "NEW", "PARTIALLY_FILLED", "PENDING_CANCEL"}


class InvalidTransition(Exception):
    pass


@dataclass
class Order:
    oid: int
    side: int            # +1 buy, -1 sell
    price: float
    qty: int
    tif: str = "DAY"     # DAY (resting, post-only) or IOC
    filled: int = 0
    status: str = "PENDING_NEW"
    created: float = 0.0
    history: list = field(default_factory=list)

    @property
    def remaining(self):
        return self.qty - self.filled

    def to(self, status, t):
        if status not in TRANSITIONS[self.status]:
            raise InvalidTransition(f"order {self.oid}: {self.status} -> {status}")
        self.history.append((t, self.status, status))
        self.status = status


class OMS:
    def __init__(self, risk: RiskConfig):
        self.risk = risk
        self.orders: dict[int, Order] = {}
        self.active: dict[int, Order] = {}
        self.next_id = 1
        self.position = 0
        self.cash = 0.0
        self.fees = 0.0
        self.msg_times = deque()
        self.killed = False
        self.kill_time = None
        self.kill_reason = ""
        self.rejects = []
        self.last_md_time = None
        self.n_msgs = 0

    # ------------------------------------------------------------ views
    def live(self, side=None):
        # `active` holds only orders that may still be live; finished ones are pruned lazily
        for oid in [k for k, o in self.active.items() if o.status not in LIVE]:
            del self.active[oid]
        return [o for o in self.active.values() if side is None or o.side == side]

    def working_qty(self, side):
        return sum(o.remaining for o in self.live(side))

    # ------------------------------------------------------------ checks
    def pre_trade(self, side, price, qty, mid, t, tif="DAY"):
        r = self.risk
        if self.killed and tif != "IOC":
            return "kill_switch"
        if self.last_md_time is None or (t - self.last_md_time) * 1e3 > r.stale_feed_ms:
            if tif != "IOC":
                return "stale_feed"
        if qty <= 0 or qty > r.max_order_size:
            return "order_size"
        if mid is not None and abs(price - mid) > r.price_collar_ticks * 0.01 and tif != "IOC":
            return "price_collar"
        if tif != "IOC":
            worst = self.position + side * (self.working_qty(side) + qty)
            if abs(worst) > r.max_inventory:
                return "inventory_limit"
            if any(abs(o.price - price) < 1e-9 for o in self.live(side)):
                return "duplicate"
            if len(self.live()) >= r.max_outstanding:
                return "max_outstanding"
        while self.msg_times and t - self.msg_times[0] > 1.0:
            self.msg_times.popleft()
        if len(self.msg_times) >= r.max_msgs_per_sec:
            return "message_rate"
        return None

    # ------------------------------------------------------------ actions
    def new_order(self, side, price, qty, mid, t, tif="DAY"):
        why = self.pre_trade(side, price, qty, mid, t, tif)
        if why:
            self.rejects.append((t, side, price, qty, why))
            return None
        o = Order(self.next_id, side, round(price, 2), qty, tif, created=t)
        self.next_id += 1
        self.orders[o.oid] = o
        self.active[o.oid] = o
        self.msg_times.append(t)
        self.n_msgs += 1
        return o

    def cancel(self, o: Order, t):
        if o.status in ("NEW", "PARTIALLY_FILLED"):
            o.to("PENDING_CANCEL", t)
            self.msg_times.append(t)
            self.n_msgs += 1
            return True
        return False

    # ------------------------------------------------------------ reports
    def on_ack(self, oid, t):
        o = self.orders[oid]
        if o.status == "PENDING_NEW":
            o.to("NEW", t)

    def on_reject(self, oid, t, reason):
        self.orders[oid].to("REJECTED", t)
        self.rejects.append((t, self.orders[oid].side, self.orders[oid].price, self.orders[oid].qty, reason))

    def on_fill(self, oid, qty, price, fee, t):
        o = self.orders[oid]
        if qty > o.remaining:
            raise InvalidTransition(f"overfill on order {oid}")
        o.filled += qty
        o.to("FILLED" if o.remaining == 0 else "PARTIALLY_FILLED", t)
        self.position += o.side * qty
        self.cash -= o.side * qty * price
        self.cash += fee
        self.fees += fee

    def on_cancel_ack(self, oid, t):
        o = self.orders[oid]
        if o.status in LIVE:
            o.to("CANCELLED", t)

    def kill(self, reason, t=None):
        self.killed = True
        self.kill_reason = reason
        self.kill_time = t
