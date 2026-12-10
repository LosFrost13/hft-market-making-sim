"""ITCH 5.0 -> LOBSTER converter (tools/itch2lobster.c): on a random ITCH stream, every event
in the window must match an independent Python model, and the Python book replay must
reproduce the converter's order book exactly."""
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mmsim.book import replay, validate
from mmsim.data.lobster import load_lobster

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_itch_to_lobster(tmp_path):
    exe = tmp_path / "itch2lobster"
    subprocess.run(["gcc", "-O2", "-o", str(exe), str(ROOT / "tools" / "itch2lobster.c")], check=True)
    itch, exp_f = tmp_path / "t.itch", tmp_path / "exp.pkl"
    subprocess.run([sys.executable, str(ROOT / "tools" / "itch_testgen.py"), str(itch), str(exp_f), "3"], check=True)
    with open(itch, "rb") as fh:
        subprocess.run([str(exe), str(tmp_path), "T", "36000", "43200", "5", "AAPL", "MSFT"], stdin=fh, check=True)
    exp = pickle.load(open(exp_f, "rb"))
    for sym in ("AAPL", "MSFT"):
        m, b, _ = load_lobster(tmp_path / f"{sym}_T_36000_43200_message_5.csv",
                               tmp_path / f"{sym}_T_36000_43200_orderbook_5.csv", 5)
        v = validate(replay(m, 5), b, 5)
        assert v["top_of_book_match_rate"] == 1.0 and v["full_depth_match_rate"] == 1.0
        live = m[m["time"] > 36000.0]                      # events after the opening book dump
        em = np.array([e[0] for e in exp[sym]])
        assert len(live) == len(em)
        assert (live[["type", "order_id", "size", "price", "direction"]].to_numpy() == em[:, 1:]).all()
        assert (b.iloc[-1].to_numpy() == np.array(exp[sym][-1][1])).all()
