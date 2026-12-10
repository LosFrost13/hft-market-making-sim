"""Event-driven exchange simulator + strategy loop.

Clock model (one-way latency L):
  * historical event n happens at the exchange at t_n;
    the strategy *observes* it at t_n + L
  * a strategy order/cancel sent at time s reaches the exchange at s + L;
    acknowledgements and fills reach the strategy L after they happen
Matching rules for our orders against the historical stream:
  * resting (post-only) orders join the BACK of the FIFO queue at their
    price; the exact set of historical orders ahead is remembered
  * cancellations of orders ahead move us up the queue
  * an execution at our price fills us only if the executed historical
    order was BEHIND us (the aggressor would have reached us first);
    executions of orders ahead just shorten the queue
  * an execution at a worse price than ours means our level was swept:
    we fill in full
  * a touched price alone never fills us ("queue_model" switches to an
    optimistic or a trade-through-only model for sensitivity analysis)
  * IOC orders take displayed liquidity level by level and pay taker fees
Limitation (disclosed): historical replay cannot show how other traders
would have reacted to our orders; liquidity we take is not removed from
the replayed book.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .book import OrderBook
from .features import clean_price
from .config import PRICE_SCALE, TICK, Config
from .oms import LIVE, OMS
from .strategies import Obs, Policy


@dataclass
class RestingOrder:
    oid: int
    side: int
    price: int                       # LOBSTER units
    remaining: int
    ahead: dict                      # historical oid -> size still ahead of us


@dataclass
class DayResult:
    fills: pd.DataFrame
    inventory: pd.DataFrame
    oms: OMS
    exchange_orders: dict
    recon_log: list = field(default_factory=list)
    end_mid: float = np.nan
    n_quotes: int = 0
    submitted_qty: int = 0


def _p(x_dollars):
    return int(round(x_dollars * PRICE_SCALE))


def run_day(messages: pd.DataFrame, recon: pd.DataFrame, policy: Policy, cfg: Config,
            latency_ms: float, pred_move: np.ndarray | None = None, queue_model: str = "fifo",
            disconnect: tuple | None = None) -> DayResult:
    L = latency_ms / 1000.0
    T = messages["time"].to_numpy()
    M = messages[["type", "order_id", "size", "price", "direction"]].to_numpy()
    ap = clean_price(recon["ask_price_1"])
    bp = clean_price(recon["bid_price_1"])
    mid_arr = (ap + bp) / 2
    # observed volatility: realised variance of mid changes per second (past only)
    dm = pd.Series(np.diff(mid_arr, prepend=mid_arr[0]))
    dt = pd.Series(np.diff(T, prepend=T[0]))
    sig2 = (dm.pow(2).rolling(500, min_periods=50).sum()
            / dt.rolling(500, min_periods=50).sum().clip(lower=1.0)).bfill().to_numpy()
    warmup_end = cfg.data.session_start + 30.0          # no quoting while the opening book builds
    close_t = cfg.data.session_start + cfg.data.session_seconds
    rc, sc = cfg.risk, cfg.strategy

    bk = OrderBook()
    oms = OMS(rc)
    resting: dict[int, RestingOrder] = {}
    ex_status: dict[int, dict] = {}            # exchange-side truth per order
    fills, inv_rows, recon_log = [], [], []
    heap, seq = [], [0]
    applied: set = set()                       # fill ids the strategy has booked
    last_change = {1: -1e9, -1: -1e9}
    state = {"disconnected": False, "flattening": False, "n_quotes": 0, "submitted": 0}

    def push(t, kind, data):
        seq[0] += 1
        heapq.heappush(heap, (t, seq[0], kind, data))

    def is_disc(t):
        return disconnect is not None and disconnect[0] <= t < disconnect[0] + disconnect[1]

    # ------------------------------------------------------------ exchange side
    def ex_fill(o: RestingOrder, qty, t, price_int=None, liq="M"):
        qty = min(qty, o.remaining)
        if qty <= 0:
            return
        px = (price_int if price_int is not None else o.price) / PRICE_SCALE
        o.remaining -= qty
        fee = qty * (cfg.fees.maker_rebate if liq == "M" else -cfg.fees.taker_fee)
        st = ex_status[o.oid]
        st["filled"] += qty
        fid = len(fills)
        fills.append({"time": t, "oid": o.oid, "side": o.side, "price": px, "qty": qty,
                      "liquidity": liq, "fee": fee, "mid": None})
        push(t + L, "fill", (fid, o.oid, qty, px, fee))
        if o.remaining == 0:
            resting.pop(o.oid, None)
            st["status"] = "FILLED"

    def ex_arrive_new(t, order):
        st = {"filled": 0, "status": "NEW", "qty": order.qty, "side": order.side}
        ex_status[order.oid] = st
        price = _p(order.price)
        best_opp = bk.best(-order.side)
        if order.tif == "IOC":
            remaining = order.qty
            levels = sorted(bk.levels[-order.side], reverse=(order.side == -1))
            o = RestingOrder(order.oid, order.side, price, order.qty, {})
            for lv in levels:
                if (order.side == 1 and lv > price) or (order.side == -1 and lv < price) or remaining <= 0:
                    break
                avail = bk.depth(-order.side, lv)
                q = min(avail, remaining)
                ex_fill(o, q, t, lv, "T")
                remaining -= q
            if o.remaining > 0:
                st["status"] = "CANCELLED"
                push(t + L, "cancel_ack", order.oid)
            return
        crosses = best_opp is not None and ((order.side == 1 and price >= best_opp) or
                                            (order.side == -1 and price <= best_opp))
        if crosses:
            st["status"] = "REJECTED"
            push(t + L, "reject", (order.oid, "post_only_would_cross"))
            return
        q = bk.levels[order.side].get(price)
        ahead = dict(q) if q else {}
        if queue_model == "optimistic":
            ahead = {}
        resting[order.oid] = RestingOrder(order.oid, order.side, price, order.qty, ahead)
        push(t + L, "ack", order.oid)

    def ex_arrive_cancel(t, oid):
        o = resting.pop(oid, None)
        if o is not None and o.remaining > 0:
            ex_status[oid]["status"] = "CANCELLED"
            push(t + L, "cancel_ack", oid)
        else:
            push(t + L, "cancel_reject", oid)

    def ex_historical(t, typ, hid, size, price, direction):
        if not resting:
            return
        for o in list(resting.values()):
            if typ == 1 and direction == -o.side:
                # a new historical order that would cross our resting order trades with us
                if (o.side == 1 and price <= o.price) or (o.side == -1 and price >= o.price):
                    ex_fill(o, size, t)
            elif typ in (2, 3) and direction == o.side and price == o.price and hid in o.ahead:
                o.ahead[hid] -= size
                if o.ahead[hid] <= 0:
                    del o.ahead[hid]
            elif typ == 4 and direction == o.side:
                better = (o.side == 1 and o.price > price) or (o.side == -1 and o.price < price)
                if better:
                    ex_fill(o, o.remaining, t)               # our level was swept
                elif price == o.price:
                    if queue_model == "trade_through":
                        continue
                    if hid in o.ahead:                       # an order ahead of us traded
                        o.ahead[hid] -= size
                        if o.ahead[hid] <= 0:
                            del o.ahead[hid]
                    else:                                    # order behind us traded: we were first
                        ex_fill(o, size, t)

    def ex_disconnect(t):
        # cancel-on-disconnect: exchange pulls all our resting orders
        for oid in list(resting):
            resting.pop(oid)
            ex_status[oid]["status"] = "CANCELLED"

    # ------------------------------------------------------------ strategy side
    def send_new(t, side, price, qty, mid, tif="DAY"):
        if state["disconnected"]:
            return None
        o = oms.new_order(side, price, qty, mid, t, tif)
        if o is not None:
            push(t + L, "arrive_new", o)
            if tif == "DAY":
                state["n_quotes"] += 1
                state["submitted"] += qty
        return o

    def send_cancel(t, o):
        if state["disconnected"]:
            return
        if oms.cancel(o, t):
            push(t + L, "arrive_cancel", o.oid)

    def reconcile_after_reconnect(t):
        """Query the exchange for the true state of every order we think is
        live, apply missed fills, mark exchange cancels, then resume."""
        diffs = []
        for fid, f in enumerate(fills):                  # fills whose reports were lost
            if fid in applied or f["time"] > t:
                continue
            o = oms.orders[f["oid"]]
            if o.status == "PENDING_NEW":
                o.to("NEW", t)
            oms.on_fill(o.oid, f["qty"], f["price"], f["fee"], t)
            applied.add(fid)
            diffs.append(("missed_fill", o.oid, f["qty"]))
        for o in list(oms.orders.values()):
            st = ex_status.get(o.oid)
            if o.status in LIVE and (st is None or st["status"] in ("CANCELLED", "REJECTED")):
                if o.status == "PENDING_NEW":
                    o.to("NEW", t)
                o.to("CANCELLED", t)
                diffs.append(("exchange_cancel", o.oid, 0))
        recon_log.append({"time": t, "diffs": diffs, "position_after": oms.position})

    def on_md(t, n):
        if state["disconnected"]:
            return
        oms.last_md_time = t
        if t < warmup_end:
            return
        mid = mid_arr[n]
        mtm = oms.cash + oms.position * mid
        if mtm < -rc.daily_loss_limit and not oms.killed:
            oms.kill("daily_loss", t)                    # risk check on every market-data update
        # only re-evaluate quotes when the top of book changed, a report arrived or the throttle elapsed
        key = (bp[n], ap[n], oms.position, len(oms.live()), oms.killed)
        if key == state.get("last_key") and (t - state.get("last_eval", -1e9)) * 1e3 < sc.requote_min_ms:
            return
        state["last_key"], state["last_eval"] = key, t
        inv_rows.append((t, oms.position, mid, mtm))
        live = oms.live()
        if t >= close_t - 60 or oms.killed:
            for o in live:
                if o.tif == "DAY" and o.status in ("NEW", "PARTIALLY_FILLED"):
                    send_cancel(t, o)
            if t >= close_t - 60 and sc.flatten_at_close and oms.position != 0 and not any(o.tif == "IOC" for o in live):
                side = -int(np.sign(oms.position))
                px = (ap[n] + 5 * TICK) if side == 1 else (bp[n] - 5 * TICK)
                send_new(t, side, round(px, 2), min(abs(oms.position), rc.max_order_size), mid, "IOC")
            return
        o = Obs(t=t, bid=bp[n], ask=ap[n], mid=mid, sigma2=float(sig2[n]),
                sigma_short=float(math.sqrt(sig2[n])), inventory=oms.position,
                pred_move=float(pred_move[n]) if pred_move is not None else 0.0,
                time_left=close_t - 60 - t)
        want_bid, want_ask = policy.quotes(o)
        for side, want in ((1, want_bid), (-1, want_ask)):
            if oms.position * side + rc.order_size > rc.max_inventory:
                want = None                                  # at the inventory limit on this side
            working = [x for x in live if x.side == side and x.tif == "DAY"]
            active = [x for x in working if x.status in ("NEW", "PARTIALLY_FILLED", "PENDING_NEW")]
            if (t - last_change[side]) * 1e3 < sc.requote_min_ms:
                continue
            changed = False
            for x in active:
                if want is None or abs(x.price - want) > 1e-9:
                    if x.status != "PENDING_NEW":
                        send_cancel(t, x)
                        changed = True
            still = [x for x in active if x.status in ("NEW", "PARTIALLY_FILLED", "PENDING_NEW")
                     and want is not None and abs(x.price - want) < 1e-9]
            if want is not None and not still and not any(x.status == "PENDING_NEW" for x in working):
                if send_new(t, side, want, rc.order_size, mid) is not None:
                    changed = True
            if changed:
                last_change[side] = t

    def handle(t, kind, data):
        if kind == "md":
            on_md(t, data)
        elif kind == "arrive_new":
            ex_arrive_new(t, data)
        elif kind == "arrive_cancel":
            ex_arrive_cancel(t, data)
        elif kind == "disconnect":
            state["disconnected"] = True
            ex_disconnect(t)
        elif kind == "reconnect":
            state["disconnected"] = False
            reconcile_after_reconnect(t)
        else:
            if state["disconnected"]:
                return                                   # report lost on the wire
            if kind == "ack":
                oms.on_ack(data, t)
            elif kind == "fill":
                fid, oid, q, px, fee = data
                if fid in applied:
                    return                               # already applied by a reconciliation
                o = oms.orders[oid]
                if o.status == "PENDING_NEW":
                    o.to("NEW", t)
                oms.on_fill(oid, q, px, fee, t)
                applied.add(fid)
            elif kind == "reject":
                o = oms.orders[data[0]]
                if o.status == "PENDING_NEW":
                    oms.on_reject(data[0], t, data[1])
            elif kind == "cancel_ack":
                o = oms.orders[data]
                if o.status == "PENDING_NEW":
                    o.to("NEW", t)
                oms.on_cancel_ack(data, t)
            elif kind == "cancel_reject":
                pass                                     # too late: a fill report is on its way

    if disconnect is not None:
        push(disconnect[0], "disconnect", None)
        push(disconnect[0] + disconnect[1], "reconnect", None)

    for n in range(len(T)):
        t = T[n]
        while heap and heap[0][0] <= t:
            tt, _, kind, data = heapq.heappop(heap)
            handle(tt, kind, data)
        typ, hid, size, price, direction = (int(v) for v in M[n])
        ex_historical(t, typ, hid, size, price, direction)
        bk.apply(typ, hid, size, price, direction)
        push(t + L, "md", n)
    while heap:
        tt, _, kind, data = heapq.heappop(heap)
        if kind != "md":
            handle(tt, kind, data)

    fl = pd.DataFrame(fills, columns=["time", "oid", "side", "price", "qty", "liquidity", "fee", "mid"])
    if len(fl):
        # prevailing (pre-trade) mid: the book just before the event that filled us
        idx = np.searchsorted(T, fl["time"].to_numpy(), side="left") - 1
        fl["mid"] = mid_arr[np.clip(idx, 0, len(T) - 1)]
    inv = pd.DataFrame(inv_rows, columns=["time", "position", "mid", "mtm"])
    return DayResult(fills=fl, inventory=inv, oms=oms, exchange_orders=ex_status, recon_log=recon_log,
                     end_mid=float(mid_arr[-1]), n_quotes=state["n_quotes"], submitted_qty=state["submitted"])
