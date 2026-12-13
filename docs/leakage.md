# Leakage pitfalls in price forecasting

Most impressive-looking crypto forecasting results are leakage. The
classic failure modes, and how this codebase avoids each:

## 1. Shuffled train/test splits

Randomly shuffling windows lets the model train on the future of its
test points; adjacent windows overlap in 13 of 14 rows, so the test set
is effectively memorised. **Here:** strictly chronological 70/15/15
split (`pipeline.chronological_split`), with a test asserting order.

## 2. Scaling on the whole series

Fitting a scaler (or target normalisation) on all data leaks the test
segment's mean and variance into training. **Here:** the feature scaler
and target scale are fitted on the training segment only.

## 3. Non-causal features

Centred moving averages, full-sample RSI/MACD computed with future
values, or "next day's open" style columns all peek ahead. **Here:**
every feature at `t` uses closes up to `t` only, and
`tests/test_features.py::test_feature_rows_are_causal` proves it by
truncating the series and checking earlier rows are unchanged.

## 4. Bidirectional = looking at the future?

A BiLSTM is often accused of cheating in forecasting. It cheats only if
the backward pass sees data after the prediction origin. **Here:** both
directions read the same past window ending at `t`; the target return
`t -> t+1` is outside the window.

## 5. Predicting price levels

Reporting MAE on price levels rewards copying yesterday's close.
**Here:** the target is the next log-return, and persistence (zero
return) is always in the table.

## 6. Seed and hyperparameter shopping

Trying 50 seeds and publishing the best manufactures skill from noise.
**Here:** one default seed, reported as measured, including the
unflattering comparison against persistence.

## 7. Survivorship and look-ahead in real data

If you bring real CSV data: use the closes as they were known at the
time (no later revisions), keep delisted/illiquid periods in, and mind
timezone alignment of daily candles across exchanges. The loader cannot
check these for you.
