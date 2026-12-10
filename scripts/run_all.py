"""End-to-end market-making research run.

    python scripts/run_all.py
Data: synthetic LOBSTER-format event streams (see README); point
mmsim.data.lobster at licensed LOBSTER files to use real data.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmsim import reporting as R  # noqa: E402
from mmsim.accounting import day_metrics  # noqa: E402
from mmsim.book import replay, validate  # noqa: E402
from mmsim.calibrate import fit_intensity, sweep_depths  # noqa: E402
import argparse  # noqa: E402

from mmsim.config import INSTRUMENTS, REAL_DATES, REAL_SYMBOLS, REPORTS_DIR, SYNTHETIC_DATA, TICK, Config  # noqa: E402
from mmsim.data import load_day  # noqa: E402
from mmsim.features import FEATURES, compute_features, labels  # noqa: E402
from mmsim.predict import fit_and_evaluate, reliability  # noqa: E402
from mmsim.simulate import run_day  # noqa: E402
from mmsim.strategies import STRATEGIES, Policy  # noqa: E402



def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def main():
    global TAG, FIG_DIR, REPORTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="real", choices=["real", "synthetic"])
    args = ap.parse_args()
    if args.source == "real":
        cfg = Config()
        symbols = list(REAL_SYMBOLS)
        TAG = (f"Nasdaq TotalView-ITCH, {len(REAL_DATES)} days ({REAL_DATES[0]} to {REAL_DATES[-1]}), "
               "10:00-11:00; replay cannot model market reaction to our orders.")
    else:
        cfg = Config(data=SYNTHETIC_DATA)
        symbols = [s.symbol for s in INSTRUMENTS]
        TAG = "Synthetic LOBSTER-format order flow with informed traders (see README)."
        REPORTS_DIR = REPORTS_DIR / "synthetic"
    FIG_DIR = REPORTS_DIR / "figures"
    REPORTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_rows, pred_rows, recon_rows, calib, summary = [], [], [], {}, {}
    import gc
    import pickle
    for sym in symbols:
        cache = REPORTS_DIR / f".partial_{sym}.pkl"         # finished symbols survive a restart
        if args.source == "real" and cache.exists():
            part = pickle.load(open(cache, "rb"))
            all_rows += part["all_rows"]; pred_rows += part["pred_rows"]; recon_rows += part["recon_rows"]
            calib[sym], summary[sym] = part["calib"], part["summary"]
            log(f"{sym}: loaded finished results")
            continue
        n0 = (len(all_rows), len(pred_rows), len(recon_rows))
        log(f"{sym}: generating / loading {cfg.data.n_days} days, replaying the book")
        days = {}
        for d in range(cfg.data.n_days):
            m, b, _ = load_day(sym, d, cfg.data)
            r = replay(m, cfg.data.levels)
            v = validate(r, b, cfg.data.levels)
            recon_rows.append({"symbol": sym, "day": d, **v})
            days[d] = {"m": m, "r": r, "f": compute_features(r)}
        if sym == symbols[0]:
            r0 = days[cfg.data.test_days[0]]["r"]
            R.fig_book_depth(r0.iloc[len(r0) // 2], FIG_DIR / "book_depth.png", TAG)

        # ---------------- calibration of fill intensity on training days
        depths = np.concatenate([sweep_depths(days[d]["m"], days[d]["r"]) for d in cfg.data.train_days])
        fit = fit_intensity(depths, len(cfg.data.train_days) * cfg.data.session_seconds)
        calib[sym] = {"A": fit["A"], "k": fit["k"]}
        log(f"{sym}: fill intensity lambda(d) = {fit['A']:.2f} exp(-{fit['k']:.0f} d)")

        # ---------------- prediction models
        frames = {d: days[d]["f"] for d in days}
        lgbm = sc = None
        for h in cfg.horizons:
            met, models, scaler, tp = fit_and_evaluate(frames, cfg, h)
            met.insert(0, "symbol", sym)
            pred_rows.append(met)
            if h == 50:
                lgbm, sc = models["lightgbm"], scaler
                if sym == symbols[0]:
                    rel = reliability(*tp["lightgbm"])
                    rel.to_csv(REPORTS_DIR / "reliability_lgbm_h50.csv")
                    R.fig_reliability(rel, FIG_DIR / "reliability.png", TAG)
        log(f"{sym}: prediction models done")
        # expected mid move ($) over 50 events = (P(up) - P(down)) x mean |move| on training days
        mv = np.concatenate([np.abs(np.r_[frames[d]["mid"].to_numpy()[50:], np.full(50, np.nan)]
                                    - frames[d]["mid"].to_numpy()) for d in cfg.data.train_days])
        mean_move = float(np.nanmean(mv[mv > 0]))
        for d in list(cfg.data.valid_days) + list(cfg.data.test_days):
            proba = lgbm.predict_proba(sc.transform(frames[d][FEATURES].to_numpy()))
            days[d]["pred"] = (proba[:, 2] - proba[:, 0]) * mean_move

        def run(name, d, lat=cfg.base_latency_ms, gamma=None, mult=None, qm="fifo", cfg_=cfg, **kw):
            sc_cfg = cfg_.strategy if mult is None else replace(cfg_.strategy, ml_skew_mult=mult)
            pol = Policy(name, sc_cfg, k=fit["k"], gamma=gamma if gamma is not None else best_gamma)
            c2 = replace(cfg_, strategy=sc_cfg)
            res = run_day(days[d]["m"], days[d]["r"], pol, c2, lat,
                          pred_move=days[d].get("pred"), queue_model=qm, **kw)
            T = days[d]["m"]["time"].to_numpy()
            mid = days[d]["f"]["mid"].to_numpy()
            return res, day_metrics(res, T, mid, cfg.markout_s)

        # ---------------- calibrate gamma and ML skew on VALIDATION days
        best_gamma = cfg.strategy.gamma
        grid = []
        for g in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
            pn = [run("avellaneda", d, gamma=g)[1]["net_pnl"] for d in cfg.data.valid_days]
            grid.append({"gamma": g, "mean_pnl": np.mean(pn), "score": np.mean(pn) - 0.5 * np.std(pn)})
        gdf = pd.DataFrame(grid)
        best_gamma = float(gdf.loc[gdf["score"].idxmax(), "gamma"])
        mgrid = []
        for mlt in (0.5, 1.0, 2.0):
            pn = [run("avellaneda_ml", d, mult=mlt)[1]["net_pnl"] for d in cfg.data.valid_days]
            mgrid.append({"mult": mlt, "mean_pnl": np.mean(pn)})
        mdf = pd.DataFrame(mgrid)
        best_mult = float(mdf.loc[mdf["mean_pnl"].idxmax(), "mult"])
        calib[sym].update(gamma=best_gamma, ml_skew_mult=best_mult,
                          gamma_grid=gdf.round(4).to_dict("records"), mult_grid=mdf.round(4).to_dict("records"))
        log(f"{sym}: validation-chosen gamma={best_gamma}, ML skew x{best_mult}")

        # ---------------- out-of-sample comparison on TEST days, latency grid
        cfg_t = replace(cfg, strategy=replace(cfg.strategy, ml_skew_mult=best_mult))
        inv_samples = {}
        for name in STRATEGIES:
            for lat in cfg.latencies_ms:
                for d in cfg.data.test_days:
                    res, met = run(name, d, lat=lat, cfg_=cfg_t)
                    all_rows.append({"symbol": sym, "strategy": name, "latency_ms": lat, "day": d,
                                     "queue_model": "fifo", **met})
                    if lat == cfg.base_latency_ms:
                        inv_samples.setdefault(name, []).append(res.inventory["position"].to_numpy())
            for qm in ("optimistic", "trade_through"):
                for d in cfg.data.test_days:
                    _, met = run(name, d, cfg_=cfg_t, qm=qm)
                    all_rows.append({"symbol": sym, "strategy": name, "latency_ms": cfg.base_latency_ms,
                                     "day": d, "queue_model": qm, **met})
        if sym == symbols[0]:
            R.fig_inventory({k: np.concatenate(v) for k, v in inv_samples.items()},
                            FIG_DIR / "inventory_distribution.png", TAG + f" {sym}, test days, 1 ms latency.")
        log(f"{sym}: test-day strategy x latency grid done")

        # ---------------- controls: disconnect + reconciliation, kill switch
        d0 = cfg.data.test_days[0]
        t_disc = cfg.data.session_start + cfg.data.session_seconds / 2
        res, met = run("avellaneda_ml", d0, cfg_=cfg_t, disconnect=(t_disc, 5.0))
        kill_cfg = replace(cfg_t, risk=replace(cfg.risk, daily_loss_limit=5.0))
        kres, kmet = run("fixed", d0, cfg_=kill_cfg)
        after_kill = [o for o in kres.oms.orders.values() if o.tif == "DAY"
                      and kres.oms.killed and o.created > kres.oms.kill_time]
        summary[sym] = {
            "disconnect_test": {"reconciliation": res.recon_log, "reconciled": met["reconciled"],
                                "end_position": met["end_position"]},
            "kill_switch_test": {"killed": kres.oms.killed, "reason": kres.oms.kill_reason,
                                 "kill_time": _kill_time(kres), "day_orders_sent_after_kill": len(after_kill),
                                 "end_position": kmet["end_position"]},
        }
        if args.source == "real":
            pickle.dump({"all_rows": all_rows[n0[0]:], "pred_rows": pred_rows[n0[1]:],
                         "recon_rows": recon_rows[n0[2]:], "calib": calib[sym], "summary": summary[sym]},
                        open(cache, "wb"))
        del days, frames
        gc.collect()

    df = pd.DataFrame(all_rows)
    df.to_csv(REPORTS_DIR / "strategy_results_by_day.csv", index=False)
    pd.concat(pred_rows).round(4).to_csv(REPORTS_DIR / "prediction_metrics.csv", index=False)
    pd.DataFrame(recon_rows).to_csv(REPORTS_DIR / "book_reconstruction_validation.csv", index=False)

    base = df[(df["queue_model"] == "fifo") & (df["latency_ms"] == cfg.base_latency_ms)]
    agg_cols = ["net_pnl", "spread_capture", "maker_rebates", "adverse_selection", "inventory_pnl",
                "hedging_and_fees", "n_fills", "fill_ratio", "quote_to_trade", "realised_spread_ticks",
                "pnl_per_fill", "inv_std", "inv_p99_abs", "intraday_max_dd", "markout_0.1s_ticks",
                "markout_1.0s_ticks", "markout_5.0s_ticks", "markout_30.0s_ticks"]
    comp = base.groupby(["symbol", "strategy"])[agg_cols].mean().round(3)
    comp.to_csv(REPORTS_DIR / "strategy_comparison.csv")
    lat = df[df["queue_model"] == "fifo"].groupby(["symbol", "strategy", "latency_ms"])["net_pnl"].mean().unstack()
    lat.round(2).to_csv(REPORTS_DIR / "latency_sensitivity.csv")
    qms = df[df["latency_ms"] == cfg.base_latency_ms].groupby(["symbol", "strategy", "queue_model"])[
        ["net_pnl", "fill_ratio"]].mean().unstack()
    qms.round(3).to_csv(REPORTS_DIR / "queue_model_sensitivity.csv")

    sym0 = symbols[0]
    primary = "avellaneda_ml"
    att = base[(base.symbol == sym0) & (base.strategy == primary)][
        ["spread_capture", "maker_rebates", "adverse_selection", "inventory_pnl", "hedging_and_fees", "net_pnl"]].sum()
    R.fig_attribution(att, FIG_DIR / "pnl_attribution.png", f"P&L attribution: {primary}, {sym0}, test days",
                      TAG + " Components are non-overlapping and sum to net P&L.")
    R.fig_latency(lat.loc[sym0], FIG_DIR / "latency_sensitivity.png", TAG + f" {sym0}, mean P&L per test day.")
    R.fig_strategy_compare(comp.loc[sym0], FIG_DIR / "strategy_comparison.png", TAG + f" {sym0}, 1 ms latency.")
    R.fig_markouts(comp.loc[sym0], FIG_DIR / "markouts.png", TAG)
    pm = pd.concat(pred_rows)
    R.fig_prediction(pm[(pm.symbol == sym0) & (pm.split == "test")], FIG_DIR / "prediction_accuracy.png", TAG)

    out = {"calibration": calib, "controls": summary,
           "book_reconstruction": {"min_top_of_book_match": float(pd.DataFrame(recon_rows)["top_of_book_match_rate"].min()),
                                   "min_full_depth_match": float(pd.DataFrame(recon_rows)["full_depth_match_rate"].min())},
           "all_runs_reconciled": bool(df["reconciled"].all()),
           "impossible_fills_total": int(df["impossible_fills"].sum()),
           "strategy_comparison": comp.reset_index().to_dict("records")}
    with open(REPORTS_DIR / "results.json", "w") as fh:
        json.dump(out, fh, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    log("done -> reports/")
    print(comp[["net_pnl", "spread_capture", "adverse_selection", "inventory_pnl", "fill_ratio", "inv_std"]])
    print(lat)


def _kill_time(res):
    return res.oms.kill_time


if __name__ == "__main__":
    main()
