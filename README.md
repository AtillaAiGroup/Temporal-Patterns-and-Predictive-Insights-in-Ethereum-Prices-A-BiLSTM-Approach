# Temporal Patterns and Predictive Insights in Ethereum Prices: A BiLSTM Approach

**A from-scratch, gradient-checked Bidirectional LSTM for next-day return
forecasting — with the baselines, leakage guards and honest negative
result that most price-prediction repos leave out.**

[![CI](https://github.com/AtillaAiGroup/Temporal-Patterns-and-Predictive-Insights-in-Ethereum-Prices-A-BiLSTM-Approach/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/Temporal-Patterns-and-Predictive-Insights-in-Ethereum-Prices-A-BiLSTM-Approach/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-zero-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

> ⚠️ **Research and education only — not financial advice.** Nothing in
> this repository is a trading signal, a recommendation, or evidence
> that Ethereum (or any asset) returns are predictably forecastable.
> The bundled benchmark runs on a clearly labelled **synthetic** series,
> and on that series the model does **not** beat predicting "no change".
> Read the results table before believing any headline, including ours.

![Measured results — persistence beats ridge and BiLSTM on synthetic data](docs/assets/results.svg)

![BiLSTM architecture — bidirectional over the observed 14-day window only](docs/assets/architecture.svg)

## Why this repo exists

Sequence models are routinely applied to crypto prices with shuffled
splits, whole-sample scaling, price-level targets and no baseline —
producing impressive-looking errors that evaporate out of sample. This
repository is the opposite exercise:

- **The BiLSTM is implemented from scratch** in pure Python (standard
  library only, zero runtime dependencies): LSTM gates, full
  backpropagation through time, Adam, gradient clipping. No framework
  black box.
- **The backward pass is proven correct**: a test checks analytic BPTT
  gradients against central-difference numerical gradients for *every*
  parameter (worst relative error < 1e-5).
- **Evaluation is leakage-safe**: chronological split, train-only
  scaling, causal features (with a truncation test proving causality),
  return targets instead of price levels.
- **Baselines are mandatory**: naive persistence and ridge regression
  sit in every results table.
- **Results are measured, not claimed**: every number below was produced
  by running this code; reproduce them with one command.

## Architecture

```
daily closes
    │
    ▼
causal features (7)          log-return · 5d return mean · RSI(14)
    │                        MACD histogram/close · 20d volatility
    │                        SMA20 deviation · 10d momentum
    ▼
14-day sliding window ──► chronological 70/15/15 split
    │                        (scaler fitted on train only)
    ├──► forward LSTM  (H=8) ──► final hidden state ──┐
    └──► backward LSTM (H=8) ──► final hidden state ──┤ concat (2H)
                                                       ▼
                                              linear head ──► next-day
                                                              log-return
baselines: persistence (zero return) · ridge on flattened window
```

Both LSTM directions read only the past window ending at day *t*; the
target is the return from *t* to *t+1*, which neither direction sees.
Bidirectionality here is over observed history, not the future being
predicted (see [`docs/leakage.md`](docs/leakage.md)).

## Quickstart

Requires Python ≥ 3.10. No runtime dependencies.

```bash
git clone https://github.com/AtillaAiGroup/Temporal-Patterns-and-Predictive-Insights-in-Ethereum-Prices-A-BiLSTM-Approach.git
cd Temporal-Patterns-and-Predictive-Insights-in-Ethereum-Prices-A-BiLSTM-Approach
pip install -e .

# Benchmark on the bundled synthetic series (~1.5 min, pure Python)
python -m eth_bilstm benchmark --seed 42

# Or the worked example
python examples/quickstart.py
```

### Bring your own data

Any CSV with a `close` column (extra columns ignored, rows in
chronological order):

```bash
python -m eth_bilstm benchmark --csv my_eth_daily.csv --epochs 25 --window 14 --hidden 8
python -m eth_bilstm benchmark --csv my_eth_daily.csv --json   # machine-readable
```

### Use it as a library

```python
from eth_bilstm import run_benchmark, synthetic_closes, load_csv_closes

closes = synthetic_closes(n=900, seed=42)        # synthetic, not market data
# closes = load_csv_closes("my_eth_daily.csv")   # your real data instead
result = run_benchmark(closes, window=14, hidden_dim=8, epochs=25, seed=42)
print(result.scores["test"]["bilstm"])
print(result.scores["test"]["persistence"])      # always compare
```

## Measured results (synthetic data)

One run of `python -m eth_bilstm benchmark --seed 42` on the bundled
synthetic series (regime-switching GBM + volatility clustering, 900
daily closes, seed 42; 851 windows = 595 train / 127 validation /
129 test; BiLSTM hidden 8, 1,041 parameters, 25 epochs; training loss
1.0398 → 0.5100). Full record: [`results/benchmark.md`](results/benchmark.md)
and [`results/benchmark.json`](results/benchmark.json).

| Split | Model | MAE ↓ | RMSE ↓ | Directional acc. | n |
|---|---|---:|---:|---:|---:|
| validation | BiLSTM | 0.02944 | 0.03830 | 0.535 | 127 |
| validation | Ridge | 0.02751 | 0.03528 | 0.543 | 127 |
| validation | **Persistence** | **0.02581** | **0.03395** | 0.000 | 127 |
| test | BiLSTM | 0.02581 | 0.03234 | 0.496 | 129 |
| test | Ridge | 0.02238 | 0.02616 | 0.465 | 129 |
| test | **Persistence** | **0.02143** | **0.02529** | 0.000 | 129 |

**Honest reading:** predicting "no change" beats both learned models on
MAE/RMSE, and test directional accuracy is at chance. Training loss
halved while held-out error did not improve — overfitting a series whose
predictable component is small next to its noise. That is the expected
outcome for daily returns, and exactly why the persistence baseline
belongs in the table. These numbers describe one synthetic series; they
say nothing about real ETH.

## Repository layout

```
src/eth_bilstm/
  lstm.py       LSTM layer, explicit gates, hand-written BPTT
  model.py      BiLSTM regressor, Adam, gradient clipping
  features.py   causal features (RSI, MACD, volatility, ...), windowing, scaler
  data.py       synthetic regime-GBM generator + CSV loader for real data
  baselines.py  persistence + closed-form ridge regression
  metrics.py    MAE, RMSE, directional accuracy
  pipeline.py   chronological split, training loop, benchmark
  cli.py        `python -m eth_bilstm benchmark [--csv ...] [--json]`
tests/          gradient check, causality, data, baselines, pipeline, CLI
docs/           theory.md · methodology.md · leakage.md
examples/       quickstart.py
results/        measured benchmark (markdown + JSON)
```

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q        # 15 tests, incl. full BPTT gradient check
```

CI runs the suite on Python 3.10, 3.11 and 3.12.

## Documentation

- [`docs/theory.md`](docs/theory.md) — LSTM/BiLSTM equations, BPTT, Adam, references.
- [`docs/methodology.md`](docs/methodology.md) — task formulation, features, protocol, limitations.
- [`docs/leakage.md`](docs/leakage.md) — the seven classic ways price-forecasting results fool themselves, and the guard against each.

## Scope and limitations

- Educational/research code. **Not financial advice**, not a trading
  system, no backtested strategy, no transaction-cost model.
- The synthetic generator mimics qualitative crypto behaviour (regimes,
  volatility clustering); it is not fitted to Ethereum and results on it
  do not transfer to real markets.
- Pure Python: clarity over speed. For production-scale training use a
  framework implementation — after checking it against the gradient
  test here.
- Single seed, single hyperparameter set, no walk-forward retraining,
  no prediction intervals. Extensions are welcome; seed shopping is not.

## History and attribution

This repository previously held an archived exploratory version of this
study. The current content is a ground-up rebuild (2026) by
[AtillAI](https://atillai.ir): new implementation, new evaluation
protocol, and results measured by running the code in this repo,
replacing any earlier unverifiable claims. The original project title
and research question are retained for continuity.

## Production work

AtillAI builds production AI systems — forecasting, document AI, RAG,
chatbots and data products — for student, research and industrial
projects: **[atillai.ir](https://atillai.ir)**.

## خلاصه فارسی

این مخزن یک پیاده‌سازی آموزشی و پژوهشی از شبکه BiLSTM برای پیش‌بینی
بازده روزانه است که کاملاً از صفر و فقط با کتابخانه استاندارد پایتون
نوشته شده و درستی گرادیان‌های آن با آزمون عددی بررسی می‌شود. داده
پیش‌فرض، داده مصنوعی است (نه داده واقعی اتریوم) و نتیجه صادقانه این
است که مدل روی این داده از پیش‌بینی ساده «بدون تغییر» بهتر عمل نمی‌کند.
این پروژه صرفاً برای پژوهش و آموزش است و توصیه مالی محسوب نمی‌شود.
برای کارهای تولیدی هوش مصنوعی: [atillai.ir](https://atillai.ir)

## License

MIT — see [LICENSE](LICENSE).
