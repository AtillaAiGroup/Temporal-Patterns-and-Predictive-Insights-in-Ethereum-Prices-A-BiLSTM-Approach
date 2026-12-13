# Measured benchmark results

Produced by running this repository's own code (no numbers copied from
anywhere else):

```bash
python -m eth_bilstm benchmark --seed 42 --json
```

- Data: **synthetic** regime-switching GBM with volatility clustering,
  900 daily closes, seed 42. Not Ethereum market data.
- Windows: 851 total (595 train / 127 validation / 129 test),
  chronological split, window = 14 days, 7 causal features.
- BiLSTM: hidden dim 8 (1,041 parameters), 25 epochs, Adam lr 0.01,
  batch 32, gradient clipping 5.0. Training loss (standardised MSE)
  1.0398 -> 0.5100.
- Machine-readable copy: `benchmark.json` in this directory.

| Split | Model | MAE | RMSE | Directional acc. | n |
|---|---|---:|---:|---:|---:|
| validation | BiLSTM | 0.02944 | 0.03830 | 0.535 | 127 |
| validation | Ridge | 0.02751 | 0.03528 | 0.543 | 127 |
| validation | Persistence (zero return) | **0.02581** | **0.03395** | 0.000 | 127 |
| test | BiLSTM | 0.02581 | 0.03234 | 0.496 | 129 |
| test | Ridge | 0.02238 | 0.02616 | 0.465 | 129 |
| test | Persistence (zero return) | **0.02143** | **0.02529** | 0.000 | 129 |

## Reading this honestly

Persistence -- predicting no change -- beats both learned models on
MAE/RMSE on both held-out segments, and directional accuracy is at
chance level on the test segment. Training loss halved while held-out
error did not improve: overfitting to a mostly-noise series. This is
the expected outcome for daily return forecasting and the reason the
baselines are mandatory. These numbers describe behaviour on one
synthetic series; they are not evidence about real ETH and are not
financial advice.
