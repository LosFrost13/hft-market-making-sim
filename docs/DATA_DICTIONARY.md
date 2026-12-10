# Data dictionary

## Message file (LOBSTER schema), one row per order-book event
| Field | Type | Description |
|---|---|---|
| time | float | Seconds after midnight (nanosecond precision in real LOBSTER files) |
| type | int | 1 new limit order, 2 partial cancellation, 3 full deletion, 4 execution of a visible order, 5 hidden execution, 6 cross trade, 7 trading halt |
| order_id | int | Exchange order reference (for executions: the *resting* order that traded) |
| size | int | Shares added, cancelled or executed |
| price | int | Dollar price × 10,000 |
| direction | int | +1 buy side, −1 sell side, of the resting order. For an execution, the aggressor is on the opposite side |

## Order-book file, one row per message (state after the event)
`ask_price_i, ask_size_i, bid_price_i, bid_size_i` for i = 1..5. Empty levels use ±9,999,999,999 as the price and 0 as the size.

## Derived per-event features (`features.py`)
| Feature | Definition |
|---|---|
| spread_ticks | (ask₁ − bid₁) / tick |
| microprice_dev | (ask₁·bidsz₁ + bid₁·asksz₁)/(bidsz₁ + asksz₁) − mid, in ticks |
| imb_l1 / l3 / l5 | (bid depth − ask depth)/(bid depth + ask depth) over the top 1/3/5 levels |
| ofi_10 / 50 / 100 | Order-flow imbalance (Cont, Kukanov & Stoikov 2014) summed over the last N events, scaled by average L1 depth |
| trade_imb_50 / 200 | Signed aggressor volume / total traded volume over the last N events |
| cancel_rate_100 | Share of cancellations among the last 100 events |
| intensity_100 | Events per second over the last 100 events |
| realized_vol_100 | Std of mid changes (ticks) over the last 100 events |
| slope_bid / ask | log(1 + 5-level depth / price span in ticks) |
| log_q_bid / ask | log(1 + L1 size) |
| mom_10 / 50 / 100 | Mid change over the last N events, in ticks |
| time_since_trade | log(1 + seconds since the last execution) |
| last_trade_sign | Aggressor side of the last trade |
| label (h) | Sign of the mid change over the next h events (−1/0/+1). Never used as a feature |

## Simulator outputs (`reports/`)
| File | Content |
|---|---|
| strategy_results_by_day.csv | One row per symbol × strategy × latency × queue model × test day: P&L components, fills, fill ratio, quote-to-trade, markouts, inventory statistics, reconciliation flag, impossible-fill count |
| strategy_comparison.csv | Averages at 1 ms latency, FIFO queue |
| latency_sensitivity.csv / queue_model_sensitivity.csv | Sensitivity grids |
| prediction_metrics.csv | Model × horizon × split metrics |
| book_reconstruction_validation.csv | Match rate of replayed vs reference book, per day |
| results.json | Calibration (A, k, γ, ML skew), control tests (kill switch, disconnect), summary |
