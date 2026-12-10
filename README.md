# High-Frequency Electronic Market Making: Event-Driven Simulator

A research simulator for two-sided quoting on a limit order book. It covers:

* order-by-order book reconstruction from **real Nasdaq TotalView-ITCH data** (converted to LOBSTER format by a C tool);
* 22 microstructure features;
* short-term price prediction (imbalance rule, logistic regression, random forest, LightGBM);
* Avellaneda-Stoikov inventory-aware quoting, with and without an ML skew;
* an order management system with pre-trade risk controls and a kill switch;
* a latency-aware, **queue-position-aware** matching simulator;
* non-overlapping P&L attribution.

Virtu Financial's public disclosures motivate the workflow. Nothing here implies production-grade low-latency performance.

## Data

* **Source:** Nasdaq TotalView-ITCH 5.0, the full order-by-order feed, from Nasdaq's public sample files. The brief names this source.
* **Days and instruments:** 10 trading days (28 Nov – 18 Dec 2025 and 12 Jun 2026) for **MSFT and INTC**, 10:00–11:00 each day. That is about 9.7 million events.
* **Conversion:** `tools/itch2lobster.c` streams each 5–18 GB file and keeps the chosen stocks. It writes LOBSTER-format message and order-book files, with the resting book at 10:00 written as opening orders. A unit test checks it against an independent Python model.
* **Splits:** days 1–5 train, 6–7 validation, 8–10 locked test.

```bash
bash scripts/fetch_itch.sh          # ~40 min: streams 10 ITCH days, writes data/real/
python scripts/run_all.py           # real data, ~45 min
python scripts/run_all.py --source synthetic   # simulated validation -> reports/synthetic/
```

![Attribution](reports/figures/pnl_attribution.png)

## Results on real data: 3 out-of-sample test days per stock, 1 ms latency, FIFO queue

Fill intensity, risk aversion γ and the ML skew were fitted on training and validation days only. P&L is per 1-hour session, quoting 100 shares with a ±1,000-share inventory limit. Maker rebate is $0.0020 a share and taker fee $0.0030.

| Stock | Strategy | Net P&L / day | Spread capture | Rebates | Adverse selection | Inventory P&L | Fill ratio | 1 s markout (ticks) |
|---|---|---|---|---|---|---|---|---|
| MSFT | Volatility-adjusted | **−$803** | $1,247 | $140 | −$2,833 | $693 | 4% | −2.2 |
| MSFT | Fixed spread (join touch) | −$3,990 | $729 | $385 | −$7,005 | $1,960 | 20% | −3.3 |
| MSFT | A-S + ML skew | −$4,687 | −$496 | $298 | −$4,999 | $523 | 12% | −3.7 |
| MSFT | Avellaneda-Stoikov | −$5,548 | −$628 | $279 | −$4,792 | −$397 | 14% | −3.9 |
| INTC | Volatility-adjusted | **−$1,043** | $122 | $54 | −$274 | −$941 | 2% | −0.3 |
| INTC | A-S + ML skew | −$1,554 | −$123 | $288 | −$1,877 | $162 | 11% | −0.8 |
| INTC | Avellaneda-Stoikov | −$1,588 | −$170 | $239 | −$1,711 | $55 | 10% | −0.7 |
| INTC | Fixed spread (join touch) | −$2,328 | $524 | $517 | −$2,962 | −$391 | 29% | −0.7 |

### What the real data says
* **Every strategy loses money, almost all of it to adverse selection.** Fills are followed by an adverse move straight away. For most strategies the markout is already about −0.7 ticks (INTC) and −3 to −3.5 ticks (MSFT) after 0.1 seconds, and it stays there. A quote that reacts in 1 ms and joins the back of the queue gets filled mainly when better-informed or faster traders want it to. Real market makers survive on queue priority, sub-microsecond reactions and much larger order flow.
* **Inventory-aware quoting controls risk; it does not create edge.** Avellaneda-Stoikov keeps inventory about four times tighter than fixed-spread quoting (sd 140 vs 556 shares on MSFT; 67 vs 508 on INTC).
* **The ML skew helps a little.** On MSFT it cut the loss from −$5,548 to −$4,687 a day, mainly through better inventory P&L. On INTC the gain is small (−$1,588 to −$1,554).
* **Quoting wider loses least.** The volatility-adjusted spread fills rarely (2–4% of quotes) and has the smallest losses. In this replay, not trading beats trading badly.
* **Prediction works, but not enough to pay for the spread.** LightGBM reaches 43–53% balanced accuracy on test days (3 classes, chance 33%). The imbalance rule is close to chance.
* **Latency and queue assumptions change the size of the loss, not its sign.** The biggest effect is on MSFT volatility-adjusted quotes: −$444 a day at 0.1 ms against −$1,431 at 50 ms. Every latency and queue setting loses. See `reports/latency_sensitivity.csv` and `reports/queue_model_sensitivity.csv`.
* **Honest bottom line:** a slow participant replaying real Nasdaq flow cannot make money making markets in MSFT or INTC. The platform measures *why*, with attribution that closes exactly. A historical replay also cannot show how other traders would have reacted to our orders, as the brief notes.

| Check on real data | Result |
|---|---|
| Book reconstruction vs ITCH-derived reference | **100% of 9.7 million events** match at all 5 levels |
| Cash and inventory reconciled | Every run reconciles; 0 impossible fills |
| Kill switch | Triggers on the daily loss limit; 0 orders sent after it |
| Disconnect at 10:30 | Exchange cancels detected, state reconciled before re-quoting |

The same code on **simulated order flow** with a known efficient price earns +$350 to +$800 a day with the ML skew ([`reports/synthetic/`](reports/synthetic/)). That shows the strategies and accounting work when the market maker is not outgunned.

## Architecture

```mermaid
flowchart LR
    D[LOBSTER messages<br/>add / cancel / execute] --> B[Order-book replay<br/>FIFO queues per level]
    B --> F[22 microstructure features<br/>imbalance, OFI, microprice...]
    F --> P[Price prediction<br/>LightGBM etc.]
    P --> Q[Quoting policy<br/>Avellaneda-Stoikov + ML skew]
    B --> Q
    Q --> O[OMS + pre-trade risk<br/>collar, size, inventory, duplicates,<br/>msg rate, stale feed, kill switch]
    O -->|latency L| X[Exchange simulator<br/>queue position, partial fills,<br/>fees / rebates, cancel races]
    X -->|latency L| O
    X --> A[Ledger, reconciliation,<br/>P&L attribution, markouts]
```

## How the brief maps to the code

| Brief section | Implementation |
|---|---|
| 01 Tick data pipeline | `data/generator.py` (LOBSTER-format synthetic events, 2 instruments × 16 days, about 50k events per day), `data/lobster.py` (real files) |
| 02 Book reconstruction | `book.py`: FIFO replay of submissions, partial cancels, deletions and executions; placeholder volume for orders older than the file. **Validated against the reference book on 100% of events, all levels** |
| 03 Features | `features.py`: depth imbalance (L1/L3/L5), order-flow imbalance (Cont et al.) at 3 windows, microprice deviation, trade imbalance, cancel rate, event intensity, realised volatility, book slope, queue depth, momentum, time since last trade |
| 04 Prediction | `predict.py`: imbalance baseline, logistic, random forest, LightGBM. Chronological day splits with per-day purging. Balanced accuracy, Brier score, reliability curve, markouts |
| 05 Quoting | `strategies.py`: abstract `QuotingPolicy` base class with `FixedSpreadPolicy`, `VolAdjustedPolicy`, `AvellanedaStoikovPolicy` (r = s − qγσ²(T−t), δ = γσ²(T−t) + (2/γ)ln(1+γ/k)) and `AvellanedaStoikovMLPolicy`, which subclasses A-S and overrides only the reference price. Tick rounding and post-only eligibility. `calibrate.py` fits λ(δ) = A·e^(−kδ) from market-order sweep depths |
| 06 OMS | `oms.py`: unique IDs, explicit state machine (invalid transitions raise), cancel/fill races, cash and inventory updated **only from fills** |
| 07 Exchange simulator | `simulate.py`: one-way latency on market data, orders and reports; FIFO queue position from actual order IDs ahead; trade-through fills; partial fills; maker rebate $0.0020 and taker fee $0.0030; latency grid 0.1/1/5/10/50 ms |
| 08 Risk controls | Price collar, order size, inventory incl. working orders (±1,000), duplicates, max outstanding, message rate, stale feed, daily-loss kill switch. **Disconnect test**: the exchange cancels resting orders on disconnect, then the strategy reconciles with the exchange before restarting |
| 09 Attribution | `accounting.py`: spread capture, rebates, adverse selection (1 s markout), inventory P&L, hedging & fees. They sum exactly to cash + inventory at the closing mid |
| 10 Comparison | Fill ratio, quote-to-trade, realised spread, markouts at 0.1/1/5/30 s, inventory distribution, P&L per fill, intraday drawdown, latency and queue-model sensitivity |

## Acceptance criteria

| Criterion | Evidence |
|---|---|
| Deterministic event replay | Identical fills on repeated runs (`test_deterministic_replay`). The ITCH converter is tested against an independent model (`test_itch_converter`) |
| Correct order state transitions | State machine enforced; invalid transitions and overfills raise (`test_order_state_machine`) |
| No impossible fills | Every maker fill at the order's limit price, taker fills within the limit, cumulative ≤ order size: **0 violations across every real-data simulation** |
| Reconciled cash and inventory | Strategy-side cash and position equal the exchange ledger in every run, and attribution equals cash + inventory × mid |
| Tested shutdown controls | Kill switch triggered by the loss limit: no new quotes afterwards, book flattened. Disconnect: exchange cancels found and reconciled |
| Out-of-sample comparison vs baseline | 3 locked test days per stock (real data). Fixed spread is the baseline |
| Sensitivity to queue and latency assumptions | `reports/queue_model_sensitivity.csv`, `reports/latency_sensitivity.csv` |

## Running it

```bash
pip install -r requirements.txt
bash scripts/fetch_itch.sh                     # real Nasdaq ITCH data -> data/real/ (~40 min)
python scripts/run_all.py                      # real data (~45 min)
python scripts/run_all.py --source synthetic   # simulated flow (~11 min) -> reports/synthetic/
pytest -q                                      # 16 tests
streamlit run dashboard/app.py
```

## Code design
* **Strategies:** `QuotingPolicy` (abstract) → `FixedSpreadPolicy`, `VolAdjustedPolicy`, `AvellanedaStoikovPolicy` → `AvellanedaStoikovMLPolicy`. Adding a strategy means one new subclass with a `quotes()` method.
* **Stateful components are classes:** `OrderBook` (FIFO price levels), `Order` (state machine that raises on invalid transitions), `OMS` (cash, inventory, pre-trade checks), `ImbalanceRule` (a scikit-learn-compatible estimator).
* **Configuration and results:** typed dataclasses (`Config`, `RiskConfig`, `DayResult`, ...).
* **Pure functions for maths:** features, labels, calibration and attribution are side-effect-free functions, so they are easy to test.

## Limitations
* **Counterfactual reactions.** Historical replay cannot show how other traders would have reacted to our quotes, and liquidity we take is not removed from the replayed book.
* **Short sample.** 10 days of one hour each for two stocks. Opens, closes and auctions are not covered. The free Nasdaq sample days are not consecutive (Nov–Dec 2025 plus one day in Jun 2026).
* **Edge-of-grid γ.** On INTC, validation picked the smallest γ in the grid (0.0005). A wider grid is the next step.
* **Our latency.** 1 ms is slow next to colocated market makers, so our quotes are often stale. That is a main driver of the adverse selection.
* **No hedge instrument.** Inventory is flattened with marketable orders in the final minute.
* **No DeepLOB.** It is listed as optional in the brief and is not included.

## Tech stack
Python · NumPy · pandas · scikit-learn · LightGBM · Matplotlib · Plotly · Streamlit · pytest · Parquet
