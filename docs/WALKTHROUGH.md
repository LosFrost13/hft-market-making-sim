# Walkthrough: explaining this project in an interview

**One-line pitch.** "I built an event-driven simulator of an electronic market maker. It replays an order book message by message, predicts very-short-term price moves, posts buy and sell quotes that lean against its inventory, and runs every order through an order-management system with pre-trade risk checks. Then it breaks down exactly where the money came from: the spread earned, the rebates, the losses to better-informed traders, and the inventory risk."

## The idea
A market maker always shows a price to buy (bid) and a price to sell (ask). If it buys at 99.99 and sells at 100.01, it earns the 2-cent spread plus an exchange rebate for providing liquidity. There are two dangers:
1. **Adverse selection.** The traders who hit your quote often know something. You buy just before the price drops.
2. **Inventory risk.** If you keep buying, you hold a growing position that loses money if the price falls.

## Step by step
1. **Tick data and the order book.** Exchanges publish every order event: add, cancel, execute. Replaying these in order rebuilds the *limit order book*, the queue of resting orders at each price. My reconstruction matches the reference book on 100% of events. Real data (LOBSTER, ITCH) is licensed, so the default run uses a simulator that writes the same LOBSTER file format and includes informed traders. Real files can be dropped in.
2. **Microstructure features.** Order-book imbalance (more size on the bid than the ask means the price tends to tick up), order-flow imbalance, microprice, trade imbalance, cancellation rate, volatility, and so on: 22 features.
3. **Prediction.** Will the mid-price go up, down or stay flat over the next 10/50/100 events? Compared models: a simple imbalance rule, logistic regression, random forest and LightGBM, on chronological train/validation/test days. LightGBM is best (54% balanced accuracy over three classes at 10 events, where chance is 33%). The important metric is the *markout*: how far the price actually moves in the predicted direction.
4. **Quoting: Avellaneda-Stoikov.** Quote around a *reservation price* r = mid − q·γ·σ²·(T−t). When long (q > 0), both quotes move down, so you are more likely to sell and less likely to buy, which pushes inventory back toward zero. The width comes from risk aversion γ and how fast fills decay with distance from the mid (k, fitted from the data). The ML version also shifts quotes toward the predicted price move.
5. **OMS and risk controls.** Every order passes a state machine (pending → acked → partially filled → filled / cancelled) and pre-trade checks: price collar, order size, inventory limit including working orders, duplicate detection, max outstanding orders, message-rate limit, stale-feed check, and a daily-loss kill switch. Cash and position change only on actual fills, never on intended orders.
6. **Exchange simulator.** The key honesty point: **touching a price doesn't mean you got filled.** My order joins the back of the queue. It fills only when the orders ahead of it are gone, or when someone trades through its price. Latency is modelled both ways (0.1–50 ms). A disconnect test shows the exchange cancelling my orders and my system reconciling with the exchange before quoting again.
7. **P&L attribution.** Every fill's P&L splits exactly into spread capture, rebates, adverse selection (the move in the next second), inventory P&L, and hedging/fees (the cost of flattening at the close).

## Likely questions
* *Why is the fill model important?* Assuming you're filled whenever the price touches your quote massively overstates P&L. My sensitivity test shows the "front of queue" assumption roughly triples P&L compared with honest FIFO queueing.
* *Why does inventory skew matter?* The fixed-spread strategy earns similar gross spread but carries about twice the inventory risk, with daily P&L swinging much more (see the per-day standard deviation).
* *Limitations?* Historical replay can't show how other traders would have reacted to my orders. The synthetic flow is calmer than a real open or a news event. And there's no hedging instrument, so inventory is flattened with marketable orders at the close.
