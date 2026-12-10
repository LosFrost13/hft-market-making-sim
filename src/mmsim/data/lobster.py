"""Loader for real LOBSTER files (https://lobsterdata.com, licensed).

LOBSTER ships two CSVs per instrument-day without headers:
  <TICKER>_<DATE>_<start>_<end>_message_<L>.csv     time,type,order_id,size,price,direction
  <TICKER>_<DATE>_<start>_<end>_orderbook_<L>.csv   ask_p1,ask_s1,bid_p1,bid_s1,...
The rest of the pipeline consumes exactly these columns.  Types 5 (hidden
execution), 6 (cross trade) and 7 (halt) are kept in the stream; the book
replay ignores 5/6 (they do not touch displayed liquidity) and stops on 7.
"""
from __future__ import annotations

import pandas as pd


def load_lobster(message_csv: str, orderbook_csv: str, levels: int):
    m = pd.read_csv(message_csv, header=None,
                    names=["time", "type", "order_id", "size", "price", "direction"])
    cols = []
    for i in range(1, levels + 1):
        cols += [f"ask_price_{i}", f"ask_size_{i}", f"bid_price_{i}", f"bid_size_{i}"]
    b = pd.read_csv(orderbook_csv, header=None, names=cols)
    return m, b, None
