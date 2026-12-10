import numpy as np
import pytest

from mmsim.book import validate
from mmsim.config import RiskConfig
from mmsim.oms import OMS, InvalidTransition, Order


def test_reconstruction_matches_reference(day):
    m, b, r = day
    v = validate(r, b)
    assert v["top_of_book_match_rate"] == 1.0 and v["full_depth_match_rate"] == 1.0


def test_order_state_machine():
    o = Order(1, 1, 99.99, 100)
    o.to("NEW", 0)
    o.to("PARTIALLY_FILLED", 1)
    o.to("PENDING_CANCEL", 2)
    o.to("PARTIALLY_FILLED", 3)     # fill races the cancel
    o.to("CANCELLED", 4)
    with pytest.raises(InvalidTransition):
        o.to("NEW", 5)
    f = Order(2, -1, 100.01, 100)
    f.to("REJECTED", 0)
    with pytest.raises(InvalidTransition):
        f.to("FILLED", 1)


def test_fills_drive_position_and_overfill_is_impossible():
    oms = OMS(RiskConfig())
    oms.last_md_time = 0.0
    o = oms.new_order(1, 99.99, 100, 100.0, 0.0)
    oms.on_ack(o.oid, 0.001)
    assert oms.position == 0 and oms.cash == 0          # intent does not move the book
    oms.on_fill(o.oid, 60, 99.99, 0.12, 0.01)
    assert oms.position == 60 and np.isclose(oms.cash, -60 * 99.99 + 0.12)
    with pytest.raises(InvalidTransition):
        oms.on_fill(o.oid, 50, 99.99, 0.1, 0.02)


def test_pre_trade_checks():
    r = RiskConfig()
    oms = OMS(r)
    assert oms.new_order(1, 99.99, 100, 100.0, 0.0) is None          # no market data yet
    oms.last_md_time = 0.0
    assert oms.new_order(1, 99.0, 100, 100.0, 0.0) is None           # 100 ticks away: collar
    assert oms.new_order(1, 99.99, 10_000, 100.0, 0.0) is None       # size
    assert oms.new_order(1, 99.99, 100, 100.0, 0.0) is not None
    assert oms.new_order(1, 99.99, 100, 100.0, 0.0) is None          # duplicate price
    oms.position = 950
    assert oms.new_order(1, 99.98, 100, 100.0, 0.0) is None          # inventory incl. working orders
    oms.position = 0
    oms.kill("test", 0.0)
    assert oms.new_order(-1, 100.02, 100, 100.0, 0.0) is None        # kill switch
    oms.last_md_time = -10.0
    reasons = {x[-1] for x in oms.rejects}
    assert {"stale_feed", "price_collar", "order_size", "duplicate", "inventory_limit", "kill_switch"} <= reasons


def test_message_rate_limit():
    oms = OMS(RiskConfig(max_msgs_per_sec=3, max_outstanding=100, max_inventory=10_000))
    oms.last_md_time = 0.0
    sent = [oms.new_order(1, 99.90 + i * 0.01, 100, 100.0, 0.0) for i in range(5)]
    assert sum(o is not None for o in sent) == 3
    assert oms.rejects[-1][-1] == "message_rate"
