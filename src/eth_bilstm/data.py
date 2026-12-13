"""Data: a clearly-labelled synthetic series, and a CSV loader for real data.

The bundled generator produces a *synthetic, ETH-like* daily close series
from a regime-switching geometric Brownian motion with GARCH-style
volatility clustering.  It is not market data, it was not fitted to
Ethereum, and results on it say nothing about real ETH predictability.
It exists so the pipeline can be run, tested and benchmarked offline and
reproducibly.  Use :func:`load_csv_closes` to bring your own data.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

# (daily drift, baseline daily volatility) per regime.
_REGIMES = {
    "bull": (0.004, 0.028),
    "bear": (-0.004, 0.038),
    "sideways": (0.0002, 0.016),
}
# Row-stochastic regime transition probabilities (persistent regimes).
_TRANSITIONS = {
    "bull": (("bull", 0.96), ("sideways", 0.03), ("bear", 0.01)),
    "bear": (("bear", 0.95), ("sideways", 0.04), ("bull", 0.01)),
    "sideways": (("sideways", 0.94), ("bull", 0.03), ("bear", 0.03)),
}


def synthetic_closes(n: int = 900, seed: int = 42,
                     start_price: float = 2000.0) -> list[float]:
    """Seeded synthetic daily closes (regime GBM + volatility clustering).

    Log-returns follow ``r_t = mu_regime + sigma_t * eps_t`` with
    ``sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2``
    rescaled toward the current regime's baseline volatility, which
    produces the volatility clustering seen in crypto markets.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = random.Random(seed)
    regime = "sideways"
    _, base_vol = _REGIMES[regime]
    var = base_vol ** 2
    price = start_price
    closes = [price]
    prev_r = 0.0
    for _ in range(n - 1):
        # Regime transition.
        u, acc = rng.random(), 0.0
        for nxt, prob in _TRANSITIONS[regime]:
            acc += prob
            if u <= acc:
                regime = nxt
                break
        drift, base_vol = _REGIMES[regime]
        omega = 0.05 * base_vol ** 2
        var = omega + 0.12 * prev_r ** 2 + 0.83 * var
        sigma = math.sqrt(max(var, 1e-10))
        r = drift + sigma * rng.gauss(0.0, 1.0)
        price *= math.exp(r)
        closes.append(price)
        prev_r = r
    return closes


def load_csv_closes(path: str | Path) -> list[float]:
    """Load daily closes from a CSV file with a ``close`` column.

    Column matching is case-insensitive; extra columns (date, open, high,
    low, volume, ...) are ignored.  Rows are used in file order, so sort
    your file chronologically first.  Raises ``ValueError`` with a clear
    message on a missing column, a non-numeric value, or a non-positive
    price.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file (no header row)")
        close_col = next((name for name in reader.fieldnames
                          if name.strip().lower() == "close"), None)
        if close_col is None:
            raise ValueError(
                f"{path}: no 'close' column found "
                f"(columns present: {', '.join(reader.fieldnames)})")
        closes: list[float] = []
        for line_no, row in enumerate(reader, start=2):
            raw = (row.get(close_col) or "").strip()
            if not raw:
                continue
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(
                    f"{path} line {line_no}: close value {raw!r} is not numeric"
                ) from None
            if value <= 0.0 or not math.isfinite(value):
                raise ValueError(
                    f"{path} line {line_no}: close must be positive, got {value}")
            closes.append(value)
    if len(closes) < 50:
        raise ValueError(
            f"{path}: only {len(closes)} closes; at least 50 are needed "
            "for feature warm-up, windowing and a chronological split")
    return closes
