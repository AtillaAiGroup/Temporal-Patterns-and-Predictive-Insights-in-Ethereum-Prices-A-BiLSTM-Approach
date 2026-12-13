"""Causal feature engineering and sequence windowing.

Every feature at time ``t`` is computed only from closes up to and
including ``t``.  The prediction target for a window ending at ``t`` is
the *next* log-return, ``log(close[t+1] / close[t])``, so no feature can
see the value it predicts.  See ``docs/leakage.md``.
"""
from __future__ import annotations

import math

FEATURE_NAMES = (
    "log_return",       # r_t
    "return_mean_5",    # mean of last 5 log-returns (short trend)
    "rsi_14",           # RSI(14)/100 - 0.5  (centred momentum oscillator)
    "macd_hist_norm",   # MACD histogram / close (scale-free)
    "volatility_20",    # std of last 20 log-returns
    "sma20_deviation",  # close / SMA20 - 1 (mean-reversion signal)
    "momentum_10",      # log(close_t / close_{t-10})
)

WARMUP = 35  # first index with all features well-defined


def _ema(values: list[float], period: int) -> list[float]:
    k = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def compute_features(closes: list[float]) -> tuple[list[list[float]], list[int]]:
    """Return (feature rows, close-index of each row), after warm-up.

    Row ``k`` describes time ``indices[k]`` using closes ``[:indices[k]+1]``
    only.
    """
    n = len(closes)
    if n <= WARMUP + 1:
        raise ValueError(f"need more than {WARMUP + 1} closes, got {n}")
    if any(c <= 0 for c in closes):
        raise ValueError("closes must be positive")
    returns = [0.0] + [math.log(closes[t] / closes[t - 1]) for t in range(1, n)]

    # RSI(14) with Wilder smoothing of gains/losses.
    gains = [max(r, 0.0) for r in returns]
    losses = [max(-r, 0.0) for r in returns]
    avg_gain = sum(gains[1:15]) / 14.0
    avg_loss = sum(losses[1:15]) / 14.0
    rsi = [50.0] * n
    for t in range(15, n):
        avg_gain = (avg_gain * 13.0 + gains[t]) / 14.0
        avg_loss = (avg_loss * 13.0 + losses[t]) / 14.0
        rsi[t] = 100.0 if avg_loss == 0.0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)

    ema_fast = _ema(closes, 12)
    ema_slow = _ema(closes, 26)
    macd_line = [a - b for a, b in zip(ema_fast, ema_slow)]
    macd_signal = _ema(macd_line, 9)

    rows: list[list[float]] = []
    indices: list[int] = []
    for t in range(WARMUP, n):
        window_r = returns[t - 19:t + 1]
        mean_r = sum(window_r) / len(window_r)
        vol = math.sqrt(sum((r - mean_r) ** 2 for r in window_r) / len(window_r))
        sma20 = sum(closes[t - 19:t + 1]) / 20.0
        rows.append([
            returns[t],
            sum(returns[t - 4:t + 1]) / 5.0,
            rsi[t] / 100.0 - 0.5,
            (macd_line[t] - macd_signal[t]) / closes[t],
            vol,
            closes[t] / sma20 - 1.0,
            math.log(closes[t] / closes[t - 10]),
        ])
        indices.append(t)
    return rows, indices


def make_windows(features: list[list[float]], indices: list[int],
                 closes: list[float], window: int = 14
                 ) -> tuple[list[list[list[float]]], list[float], list[int]]:
    """Sliding windows -> (X, y, end_index).

    ``X[k]`` is ``window`` consecutive feature rows ending at close-index
    ``end_index[k]``; ``y[k]`` is the next log-return after that index.
    Windows whose target would fall outside the series are dropped.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    X: list[list[list[float]]] = []
    y: list[float] = []
    ends: list[int] = []
    for k in range(window - 1, len(features)):
        end = indices[k]
        if end + 1 >= len(closes):
            break
        X.append([list(row) for row in features[k - window + 1:k + 1]])
        y.append(math.log(closes[end + 1] / closes[end]))
        ends.append(end)
    if not X:
        raise ValueError("no windows could be built; series too short or window too large")
    return X, y, ends


class StandardScaler:
    """Per-feature standardisation fitted on training data only."""

    def __init__(self) -> None:
        self.mean: list[float] = []
        self.std: list[float] = []

    def fit(self, sequences: list[list[list[float]]]) -> "StandardScaler":
        rows = [row for seq in sequences for row in seq]
        if not rows:
            raise ValueError("cannot fit scaler on empty data")
        dim = len(rows[0])
        self.mean = [sum(r[j] for r in rows) / len(rows) for j in range(dim)]
        self.std = []
        for j in range(dim):
            var = sum((r[j] - self.mean[j]) ** 2 for r in rows) / len(rows)
            self.std.append(math.sqrt(var) if var > 0 else 1.0)
        return self

    def transform(self, sequences: list[list[list[float]]]
                  ) -> list[list[list[float]]]:
        if not self.mean:
            raise ValueError("scaler is not fitted")
        return [[[ (v - self.mean[j]) / self.std[j] for j, v in enumerate(row)]
                 for row in seq] for seq in sequences]
