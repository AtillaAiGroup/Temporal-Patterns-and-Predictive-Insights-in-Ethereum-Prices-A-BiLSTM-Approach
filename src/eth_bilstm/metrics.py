"""Evaluation metrics for next-return forecasts."""
from __future__ import annotations

import math


def _check(y_true: list[float], y_pred: list[float]) -> None:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and the same length")


def mae(y_true: list[float], y_pred: list[float]) -> float:
    _check(y_true, y_pred)
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    _check(y_true, y_pred)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def directional_accuracy(y_true: list[float], y_pred: list[float]) -> float:
    """Fraction of steps where the predicted sign matches the realised sign.

    Steps with a realised return of exactly zero are excluded; a
    prediction of exactly zero (e.g. persistence) counts as incorrect on
    every remaining step, which is the honest score for "no direction".
    """
    _check(y_true, y_pred)
    scored = [(a, b) for a, b in zip(y_true, y_pred) if a != 0.0]
    if not scored:
        return 0.0
    correct = sum(1 for a, b in scored if (a > 0) == (b > 0) and b != 0.0)
    return correct / len(scored)


def evaluate(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
        "n": float(len(y_true)),
    }
