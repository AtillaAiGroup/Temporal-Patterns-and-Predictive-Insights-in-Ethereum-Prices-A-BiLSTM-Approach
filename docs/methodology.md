# Methodology

## Task formulation

Predict the **next daily log-return**, `log(close[t+1] / close[t])`, from
a window of the last 14 days of causal features. Returns, not raw prices,
are the target: prices are non-stationary and a model can score a
flattering MAE by echoing yesterday's price, while returns force the
model to say something about *change*.

## Features (all causal, computed from closes up to `t` only)

| Feature | Definition | Intuition |
|---|---|---|
| `log_return` | `log(close[t]/close[t-1])` | most recent move |
| `return_mean_5` | mean of last 5 log-returns | short trend / regime drift |
| `rsi_14` | RSI(14)/100 - 0.5 | centred momentum oscillator |
| `macd_hist_norm` | MACD(12,26,9) histogram / close | trend acceleration, scale-free |
| `volatility_20` | std of last 20 log-returns | current risk regime |
| `sma20_deviation` | `close[t]/SMA20 - 1` | stretch from trend (mean reversion) |
| `momentum_10` | `log(close[t]/close[t-10])` | two-week momentum |

The first 35 closes are warm-up and produce no training rows.

## Data

The bundled benchmark uses a **synthetic** series: regime-switching
geometric Brownian motion (bull / bear / sideways Markov regimes with
persistent transitions) plus GARCH-style volatility clustering, seeded
for reproducibility. It mimics qualitative crypto behaviour; it is not
Ethereum data and was not fitted to Ethereum. Bring real data with
`--csv` (a CSV with a `close` column, chronological order).

## Evaluation protocol

- **Chronological split**: 70% train / 15% validation / 15% test, in
  time order. Never shuffled across time.
- **Scaler and target scale fitted on the training segment only.**
- **Baselines always reported**: naive persistence (predict zero
  return -- the random-walk forecast) and ridge regression on the
  flattened window.
- **Metrics**: MAE and RMSE on log-returns, plus directional accuracy
  (fraction of steps with the correct sign; a zero prediction scores 0).
- **One seed, reported as-is.** No seed shopping: the seed in the README
  table is the default seed, chosen before the run.

## What the benchmark actually showed

On the synthetic test segment the BiLSTM did **not** beat persistence on
MAE/RMSE, and its directional accuracy was at chance level, even though
training loss roughly halved -- a textbook overfitting signature on a
series whose predictable component (regime drift) is small relative to
its noise. That negative result is the honest headline, and it is why
the baselines are in the table: without them, an MAE of 0.026 looks
like skill; next to persistence at 0.021, it is not.

## Limitations

- Pure-Python, standard-library-only implementation: clarity over speed
  (the default benchmark takes roughly 1.5 minutes).
- One synthetic series, one seed, one hyperparameter set; no
  hyperparameter search, no walk-forward retraining, no transaction
  costs, no probabilistic forecast intervals.
- Daily closes only; no order-book, on-chain, funding-rate or sentiment
  features.
- Nothing here is evidence about real ETH predictability, and nothing
  here is financial advice.
