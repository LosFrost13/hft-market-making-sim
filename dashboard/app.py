"""Post-trade dashboard for the market-making simulator.

    streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

REP = Path(__file__).resolve().parents[1] / "reports"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.set_page_config(page_title="Market-Making Simulator", layout="wide")
if not (REP / "results.json").exists():
    st.error("Run `python scripts/run_all.py` first.")
    st.stop()
res = json.loads((REP / "results.json").read_text())
df = pd.read_csv(REP / "strategy_results_by_day.csv")
pred = pd.read_csv(REP / "prediction_metrics.csv")
recon = pd.read_csv(REP / "book_reconstruction_validation.csv")

st.title("High-frequency market making: post-trade dashboard")
sym = st.selectbox("Instrument", sorted(df["symbol"].unique()))
lat = st.select_slider("One-way latency (ms)", options=sorted(df["latency_ms"].unique()), value=1.0)
qm = st.radio("Queue model", ["fifo", "optimistic", "trade_through"], horizontal=True)
sub = df[(df.symbol == sym) & (df.latency_ms == lat) & (df.queue_model == qm)]
if sub.empty:
    st.warning("This combination was only run at 1 ms latency.")
    st.stop()
g = sub.groupby("strategy").mean(numeric_only=True)
c = st.columns(4)
best = g["net_pnl"].idxmax()
c[0].metric("Best strategy", best)
c[1].metric("Net P&L / day", f"${g.loc[best, 'net_pnl']:,.0f}")
c[2].metric("All runs reconciled", "yes" if res["all_runs_reconciled"] else "NO")
c[3].metric("Impossible fills", res["impossible_fills_total"])

t1, t2, t3, t4 = st.tabs(["Strategies", "Latency", "Prediction", "Controls & data"])
with t1:
    cols = ["spread_capture", "maker_rebates", "adverse_selection", "inventory_pnl", "hedging_and_fees"]
    long = g[cols].reset_index().melt(id_vars="strategy")
    st.plotly_chart(px.bar(long, x="strategy", y="value", color="variable", barmode="group",
                           color_discrete_sequence=SERIES, labels={"value": "$ per day"}), width="stretch")
    st.dataframe(g.round(3))
with t2:
    l2 = df[(df.symbol == sym) & (df.queue_model == "fifo")].groupby(["strategy", "latency_ms"])["net_pnl"].mean().reset_index()
    st.plotly_chart(px.line(l2, x="latency_ms", y="net_pnl", color="strategy", log_x=True, markers=True,
                            color_discrete_sequence=SERIES), width="stretch")
with t3:
    st.dataframe(pred[pred.symbol == sym])
with t4:
    st.json(res["controls"][sym])
    st.json(res["calibration"][sym])
    st.dataframe(recon[recon.symbol == sym])
