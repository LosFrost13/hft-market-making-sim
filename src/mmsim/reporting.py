"""Figures for the README / report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PRICE_SCALE
from .plotting import INK2, NEG, POS, SERIES, caption, plt, style

LABEL = {"fixed": "Fixed spread", "vol_adjusted": "Vol-adjusted", "avellaneda": "Avellaneda-Stoikov",
         "avellaneda_ml": "A-S + ML skew"}


def fig_book_depth(row, path, note):
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i in range(1, 6):
        bp, bs = row[f"bid_price_{i}"] / PRICE_SCALE, row[f"bid_size_{i}"]
        ap, as_ = row[f"ask_price_{i}"] / PRICE_SCALE, row[f"ask_size_{i}"]
        ax.barh(f"L{i}  {bp:.2f} | {ap:.2f}", -bs, color=POS, height=0.6)
        ax.barh(f"L{i}  {bp:.2f} | {ap:.2f}", as_, color=NEG, height=0.6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Displayed shares (bids left, asks right)")
    mid = (row["bid_price_1"] + row["ask_price_1"]) / 2 / PRICE_SCALE
    imb = (row["bid_size_1"] - row["ask_size_1"]) / (row["bid_size_1"] + row["ask_size_1"])
    ax.set_title(f"Reconstructed order book (mid {mid:.3f}, L1 imbalance {imb:+.2f})")
    ax.grid(axis="y", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_attribution(att: pd.Series, path, title, note):
    style()
    names = ["Spread capture", "Maker rebates", "Adverse selection", "Inventory P&L", "Hedging & fees", "Net P&L"]
    v = att.values
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(names[::-1], v[::-1], color=[POS if x >= 0 else NEG for x in v[::-1]], height=0.6)
    span = np.abs(v).max()
    for i, x in enumerate(v[::-1]):
        lab = f"${x:,.0f}" if x >= 0 else f"-${-x:,.0f}"
        ax.text(x + (0.02 * span if x >= 0 else -0.02 * span), i, lab, va="center",
                ha="left" if x >= 0 else "right", fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(min(v.min(), 0) - 0.25 * span, max(v.max(), 0) + 0.25 * span)
    ax.set_xlabel("P&L ($)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_latency(lat: pd.DataFrame, path, note):
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, (k, row) in enumerate(lat.iterrows()):
        ax.plot(row.index, row.values, marker="o", ms=5, color=SERIES[i], label=LABEL.get(k, k))
    ax.set_xscale("log")
    ax.set_xticks(list(lat.columns), [f"{x:g}" for x in lat.columns])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("One-way latency (ms, log scale)")
    ax.set_ylabel("Net P&L per day ($)")
    ax.set_title("Latency sensitivity")
    ax.legend(fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_strategy_compare(comp: pd.DataFrame, path, note):
    style()
    cols = ["spread_capture", "maker_rebates", "adverse_selection", "inventory_pnl", "hedging_and_fees"]
    names = ["Spread capture", "Rebates", "Adverse selection", "Inventory", "Hedging & fees"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(comp))
    w = 0.15
    for i, c in enumerate(cols):
        ax.bar(x + (i - 2) * w, comp[c].values, width=w, color=SERIES[i], label=names[i])
    ax.plot(x, comp["net_pnl"].values, "D", color="#191919", ms=7, label="Net P&L", ls="none")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [LABEL.get(k, k) for k in comp.index])
    ax.set_ylabel("$ per test day")
    ax.set_title("P&L components by quoting strategy")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="x", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_markouts(comp: pd.DataFrame, path, note):
    style()
    hs = [0.1, 1.0, 5.0, 30.0]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, (k, row) in enumerate(comp.iterrows()):
        ax.plot(hs, [row[f"markout_{h}s_ticks"] for h in hs], marker="o", ms=5, color=SERIES[i],
                label=LABEL.get(k, k))
    ax.set_xscale("log")
    ax.set_xticks(hs, ["0.1s", "1s", "5s", "30s"])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Markout per share (ticks)")
    ax.set_title("Maker-fill markouts: edge left after the price moves")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_inventory(inv: dict, path, note):
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bins = np.arange(-1050, 1100, 100)
    for i, (k, v) in enumerate(inv.items()):
        h, _ = np.histogram(v, bins=bins)
        ax.plot((bins[:-1] + bins[1:]) / 2, h / h.sum(), color=SERIES[i], marker="o", ms=4, label=LABEL.get(k, k))
    ax.set_xlabel("Inventory (shares)")
    ax.set_ylabel("Share of observations")
    ax.set_title("Inventory distribution by strategy (limit +-1,000)")
    ax.legend(fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_prediction(pm: pd.DataFrame, path, note):
    style()
    models = ["imbalance_rule", "logistic", "random_forest", "lightgbm"]
    hs = sorted(pm["horizon"].unique())
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    w = 0.2
    x = np.arange(len(hs))
    for i, m in enumerate(models):
        v = [pm[(pm.model == m) & (pm.horizon == h)]["balanced_accuracy"].mean() for h in hs]
        ax.bar(x + (i - 1.5) * w, v, width=w, color=SERIES[i], label=m.replace("_", " "))
    ax.axhline(1 / 3, color=INK2, lw=0.8, ls="--")
    ax.text(x[-1] + 0.45, 1 / 3, "chance", fontsize=8, color=INK2, va="bottom", ha="right")
    ax.set_xticks(x, [f"{h} events" for h in hs])
    ax.set_ylabel("Balanced accuracy (3 classes)")
    ax.set_ylim(0, max(0.7, ax.get_ylim()[1]))
    ax.set_title("Mid-price direction prediction, test days")
    ax.legend(fontsize=8, ncol=4, loc="upper center")
    ax.grid(axis="x", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_reliability(rel: pd.DataFrame, path, note):
    style()
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax.plot(rel["predicted"], rel["observed"], marker="o", ms=6, color=SERIES[0])
    ax.set_xlabel("Predicted P(up)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration, LightGBM (50 events)")
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)
