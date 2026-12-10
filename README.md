# High-Frequency Electronic Market Making: Event-Driven Simulator

A research simulator for two-sided quoting on a limit order book. It covers:

* order-by-order book reconstruction from LOBSTER-format data;
* 22 microstructure features;
* short-term price prediction (imbalance rule, logistic regression, random forest, LightGBM);
* Avellaneda-Stoikov inventory-aware quoting, with and without an ML skew;
* an order management system with pre-trade risk controls and a kill switch;
* a latency-aware, **queue-position-aware** matching simulator;
* non-overlapping P&L attribution.

Virtu Financial's public disclosures motivate the workflow. Nothing here implies production-grade low-latency performance.

![Attribution](reports/figures/pnl_attribution.png)

## Results: 6 out-of-sample test days per instrument, 1 ms one-way latency, FIFO queue model

All parameters (fill intensity k, risk aversion γ, ML skew) were fitted on training and validation days only.

| Instrument | Strategy | Net P&L / day | Daily P&L sd | Worst day | Adverse selection / day | Inventory sd (shares) | Realised spread (ticks) |
|---|---|---|---|---|---|---|---|
| SYNA | **A-S + ML skew** | **$802** | $49 | $737 | −$322 | 176 | 0.47 |
| SYNA | Avellaneda-Stoikov | $730 | $47 | $675 | −$504 | 155 | 0.33 |
| SYNA | Fixed spread (join touch) | $680 | $245 | $354 | −$574 | 314 | 0.27 |
| SYNA | Volatility-adjusted | $248 | $280 | −$84 | −$126 | 467 | 0.84 |
| SYNB | **A-S + ML skew** | **$357** | $84 | $283 | −$203 | 214 | 0.34 |
| SYNB | Avellaneda-Stoikov | $347 | $140 | $213 | −$279 | 243 | 0.29 |
| SYNB | Fixed spread (join touch) | $332 | $287 | $35 | −$280 | 251 | 0.26 |
| SYNB | Volatility-adjusted | $205 | $195 | −$52 | −$65 | 343 | 0.70 |

> **About the data.** Real order-level data (Nasdaq ITCH, LOBSTER, Databento) is licensed, so the default run uses a generator that writes **the exact LOBSTER message and order-book file format**. Its order flow mixes zero-intelligence limit orders and cancellations with informed market orders that follow a latent efficient price, which produces genuine adverse selection. Real LOBSTER files load through `mmsim.data.lobster.load_lobster` with no other code changes. Dollar figures are for one 2-hour session with 100-share quotes and a ±1,000-share inventory limit.

### What the numbers show
* **Inventory-aware quoting improves risk-adjusted P&L.** Fixed spread and Avellaneda-Stoikov earn similar gross spread. A-S keeps inventory about half as volatile (sd 155 vs 314 shares on SYNA) and cuts the day-to-day P&L sd from $245 to $47.
* **The ML skew reduces adverse selection.** Shifting the reservation price by the LightGBM forecast cuts adverse selection by 36% on SYNA (−$322 vs −$504 a day) and 27% on SYNB. That makes it the best strategy on both instruments.
* **Fill assumptions dominate.** The same strategies under a "front of the queue" assumption show 3–4× the P&L (7× for vol-adjusted). Under a "fill only on trade-through" assumption they show about 0.6×. See `reports/queue_model_sensitivity.csv`. A touched limit price is never treated as a fill in the base model.
* **Latency sensitivity is modest in this flow.** P&L falls 2–6% between 0.1 ms and 50 ms for the A-S strategies. Events arrive about 4–6 times a second, so a 50 ms delay rarely changes queue position. Real markets are burstier, so this is a lower bound.
* **Prediction.** LightGBM reaches 54% balanced accuracy (3 classes, chance 33%) 10 events ahead and is well calibrated up to about 0.75 predicted probability. Accuracy decays with horizon (45% at 50 events, 40% at 100).

| | |
|---|---|
| ![Strategies](reports/figures/strategy_comparison.png) | ![Inventory](reports/figures/inventory_distribution.png) |
| ![Latency](reports/figures/latency_sensitivity.png) | ![Markouts](reports/figures/markouts.png) |
| ![Prediction](reports/figures/prediction_accuracy.png) | ![Book](reports/figures/book_depth.png) |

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
| Deterministic event replay | Identical fills on repeated runs (`test_deterministic_replay`) |
| Correct order state transitions | State machine enforced; invalid transitions and overfills raise (`test_order_state_machine`) |
| No impossible fills | Every maker fill at the order's limit price, taker fills within the limit, cumulative ≤ order size: **0 violations across all 336 test-day simulations** |
| Reconciled cash and inventory | Strategy-side cash and position equal the exchange ledger in every run, and attribution equals cash + inventory × mid |
| Tested shutdown controls | Kill switch triggered by the loss limit: no new quotes afterwards, book flattened. Disconnect: exchange cancels found and reconciled |
| Out-of-sample comparison vs baseline | 6 locked test days per instrument. Fixed spread is the baseline |
| Sensitivity to queue and latency assumptions | `reports/queue_model_sensitivity.csv`, `reports/latency_sensitivity.csv` |

## Running it

```bash
pip install -r requirements.txt
python scripts/run_all.py        # ~11 min: generates data, trains models, runs ~380 simulated sessions
pytest -q                        # 15 tests
streamlit run dashboard/app.py
```

## Code design
* **Strategies:** `QuotingPolicy` (abstract) → `FixedSpreadPolicy`, `VolAdjustedPolicy`, `AvellanedaStoikovPolicy` → `AvellanedaStoikovMLPolicy`. Adding a strategy means one new subclass with a `quotes()` method.
* **Stateful components are classes:** `OrderBook` (FIFO price levels), `Order` (state machine that raises on invalid transitions), `OMS` (cash, inventory, pre-trade checks), `ImbalanceRule` (a scikit-learn-compatible estimator).
* **Configuration and results:** typed dataclasses (`Config`, `RiskConfig`, `DayResult`, ...).
* **Pure functions for maths:** features, labels, calibration and attribution are side-effect-free functions, so they are easy to test.

## Limitations
* **Counterfactual reactions.** Historical replay cannot show how other traders would have reacted to our quotes, and liquidity we take is not removed from the replayed book.
* **Calm synthetic flow.** The flow is stationary and calmer than real opens, news or auctions. Hidden orders and auctions are not simulated.
* **Edge-of-grid γ.** Validation picked the smallest γ in the grid (0.0005). With this flow, tighter, less risk-averse quoting paid off. A wider grid or a risk-penalized objective is the next step.
* **No hedge instrument.** Inventory is flattened with marketable orders in the final minute.
* **No DeepLOB.** It is listed as optional in the brief and is not included.

## Tech stack
Python · NumPy · pandas · scikit-learn · LightGBM · Matplotlib · Plotly · Streamlit · pytest · Parquet
