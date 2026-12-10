from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mmsim.accounting import day_metrics
from mmsim.book import replay
from mmsim.simulate import run_day
from mmsim.strategies import STRATEGIES, Obs, Policy


class OneBid:
    """Test policy: always bid 99.99, never offer."""
    def quotes(self, o):
        return 99.99, None


def _mk(rows):
    m = pd.DataFrame(rows, columns=["time", "type", "order_id", "size", "price", "direction"])
    return m, replay(m)


def test_touch_is_not_a_fill_queue_priority(cfg):
    P = lambda x: int(round(x * 10000))
    rows = [(34200.0, 1, 1, 500, P(99.99), 1), (34200.0, 1, 2, 500, P(100.01), -1),
            (34200.0, 1, 3, 300, P(99.98), 1), (34200.0, 1, 5, 300, P(100.02), -1)]
    t = 34231.0
    rows += [(t, 1, 6, 100, P(100.03), -1)]                 # first event after warm-up: we join the bid
    rows += [(t + 1, 4, 1, 300, P(99.99), 1)]               # order AHEAD of us trades: no fill
    rows += [(t + 2, 1, 4, 200, P(99.99), 1)]               # order joins BEHIND us
    rows += [(t + 3, 4, 1, 200, P(99.99), 1)]               # rest of the order ahead trades: still no fill
    rows += [(t + 4, 4, 4, 100, P(99.99), 1)]               # order behind us trades -> aggressor hit us first
    m, r = _mk(rows)
    res = run_day(m, r, OneBid(), cfg, latency_ms=1.0)
    assert len(res.fills) == 1
    assert res.fills.iloc[0]["time"] == t + 4 and res.fills.iloc[0]["qty"] == 100
    assert res.fills.iloc[0]["price"] == 99.99


@pytest.mark.parametrize("name", STRATEGIES)
def test_strategies_reconcile_without_impossible_fills(day, cfg, name):
    m, b, r = day
    res = run_day(m, r, Policy(name, cfg.strategy, k=230.0, gamma=0.002), cfg, 1.0,
                  pred_move=np.zeros(len(m)))
    from mmsim.features import compute_features
    mid = compute_features(r)["mid"].to_numpy()
    met = day_metrics(res, m["time"].to_numpy(), mid)
    assert met["impossible_fills"] == 0
    assert met["reconciled"]
    assert abs(met["net_pnl"] - met["cash_check"]) < 1e-6
    assert met["end_position"] == 0                       # flattened before the close
    assert res.inventory["position"].abs().max() <= cfg.risk.max_inventory


def test_deterministic_replay(day, cfg):
    m, b, r = day
    pol = Policy("avellaneda", cfg.strategy, k=230.0, gamma=0.002)
    a = run_day(m, r, pol, cfg, 1.0).fills
    c = run_day(m, r, pol, cfg, 1.0).fills
    pd.testing.assert_frame_equal(a, c)


def test_kill_switch_stops_quoting(day, cfg):
    m, b, r = day
    c2 = replace(cfg, risk=replace(cfg.risk, daily_loss_limit=0.25))
    res = run_day(m, r, Policy("fixed", c2.strategy, k=230.0), c2, 1.0)
    assert res.oms.killed
    late = [o for o in res.oms.orders.values() if o.tif == "DAY" and o.created > res.oms.kill_time]
    assert late == []
    assert all(o.status in ("FILLED", "CANCELLED", "REJECTED") for o in res.oms.orders.values())


def test_disconnect_cancel_on_disconnect_and_reconcile(day, cfg):
    m, b, r = day
    t0 = cfg.data.session_start + 300.0
    res = run_day(m, r, Policy("fixed", cfg.strategy, k=230.0), cfg, 1.0, disconnect=(t0, 5.0))
    assert len(res.recon_log) == 1
    ex_pos = int((res.fills["side"] * res.fills["qty"]).sum())
    assert ex_pos == res.oms.position
    # nothing rests at the exchange from before the disconnect
    assert all(st["status"] != "NEW" for oid, st in res.exchange_orders.items()
               if res.oms.orders[oid].created < t0)


def test_avellaneda_inventory_skew(cfg):
    pol = Policy("avellaneda", cfg.strategy, k=230.0, gamma=0.01)
    base = dict(t=0, bid=99.99, ask=100.01, mid=100.0, sigma2=2e-5, sigma_short=0.004, pred_move=0.0, time_left=600)
    flat = pol.quotes(Obs(inventory=0, **base))
    long_ = pol.quotes(Obs(inventory=800, **base))
    short = pol.quotes(Obs(inventory=-800, **base))
    assert long_[1] <= flat[1] and long_[0] <= flat[0]        # long inventory -> quote lower
    assert short[0] >= flat[0] and short[1] >= flat[1]


def test_policy_hierarchy(cfg):
    from mmsim.strategies import (AvellanedaStoikovMLPolicy, AvellanedaStoikovPolicy, QuotingPolicy,
                                  STRATEGIES)
    pols = [Policy(n, cfg.strategy, k=230.0) for n in STRATEGIES]
    assert all(isinstance(p, QuotingPolicy) for p in pols)
    assert isinstance(pols[3], AvellanedaStoikovMLPolicy) and isinstance(pols[3], AvellanedaStoikovPolicy)
    with pytest.raises(TypeError):
        QuotingPolicy(cfg.strategy, k=230.0)
    # with no forecast, the ML policy quotes exactly like plain Avellaneda-Stoikov
    o = Obs(t=0, bid=99.99, ask=100.01, mid=100.0, sigma2=2e-5, sigma_short=0.004, inventory=300,
            pred_move=0.0, time_left=600)
    assert pols[2].quotes(o) == pols[3].quotes(o)
    o2 = Obs(**{**o.__dict__, "pred_move": 0.03})
    assert pols[3].quotes(o2)[0] > pols[2].quotes(o2)[0]
