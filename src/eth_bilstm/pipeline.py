"""End-to-end training / benchmarking pipeline.

Chronological split (never shuffled across time): first 70% of windows
train, next 15% validation (reported, not used for model selection in
this educational implementation), final 15% test.  The feature scaler
and the target scale are fitted on the training segment only.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .baselines import RidgeRegressor, persistence_predictions
from .features import StandardScaler, compute_features, make_windows
from .metrics import evaluate
from .model import Adam, BiLSTMRegressor, clip_grad_norm


@dataclass
class BenchmarkResult:
    n_closes: int
    n_windows: int
    n_train: int
    n_val: int
    n_test: int
    window: int
    hidden_dim: int
    epochs: int
    seed: int
    train_loss_history: list[float] = field(default_factory=list)
    scores: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_closes": self.n_closes, "n_windows": self.n_windows,
            "n_train": self.n_train, "n_val": self.n_val, "n_test": self.n_test,
            "window": self.window, "hidden_dim": self.hidden_dim,
            "epochs": self.epochs, "seed": self.seed,
            "train_loss_first": self.train_loss_history[0] if self.train_loss_history else None,
            "train_loss_last": self.train_loss_history[-1] if self.train_loss_history else None,
            "scores": self.scores,
        }


def chronological_split(X, y, train_frac: float = 0.70, val_frac: float = 0.15):
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    if n_train < 10 or n - n_train - n_val < 5:
        raise ValueError("series too short for a chronological split")
    return ((X[:n_train], y[:n_train]),
            (X[n_train:n_train + n_val], y[n_train:n_train + n_val]),
            (X[n_train + n_val:], y[n_train + n_val:]))


def train_bilstm(X_train, y_train, hidden_dim: int = 8, epochs: int = 25,
                 lr: float = 0.01, batch_size: int = 32, seed: int = 0,
                 grad_clip: float = 5.0):
    """Train on standardised targets; return (model, target_std, loss history).

    Targets are divided by their training standard deviation so the
    squared-error loss is O(1); predictions must be multiplied back.
    """
    input_dim = len(X_train[0][0])
    target_std = math.sqrt(sum(v * v for v in y_train) / len(y_train)) or 1.0
    y_scaled = [v / target_std for v in y_train]
    model = BiLSTMRegressor(input_dim, hidden_dim=hidden_dim, seed=seed)
    optimiser = Adam(model.parameters(), lr=lr)
    rng = random.Random(seed + 1)
    history: list[float] = []
    indices = list(range(len(X_train)))
    for _ in range(epochs):
        rng.shuffle(indices)
        epoch_loss, seen = 0.0, 0
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            model.zero_grad()
            for idx in batch:
                epoch_loss += model.loss_and_backward(
                    X_train[idx], y_scaled[idx], scale=1.0 / len(batch))
                seen += 1
            clip_grad_norm(model.parameters(), grad_clip)
            optimiser.step()
        history.append(epoch_loss / max(seen, 1))
    return model, target_std, history


def run_benchmark(closes: list[float], window: int = 14, hidden_dim: int = 8,
                  epochs: int = 25, lr: float = 0.01, seed: int = 0,
                  ridge_lam: float = 1.0) -> BenchmarkResult:
    """Benchmark BiLSTM vs persistence vs ridge on one close series."""
    features, indices = compute_features(closes)
    X, y, _ends = make_windows(features, indices, closes, window=window)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = chronological_split(X, y)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s, X_te_s = (scaler.transform(X_tr), scaler.transform(X_va),
                              scaler.transform(X_te))

    model, target_std, history = train_bilstm(
        X_tr_s, y_tr, hidden_dim=hidden_dim, epochs=epochs, lr=lr, seed=seed)
    ridge = RidgeRegressor(lam=ridge_lam).fit(X_tr_s, y_tr)

    def bilstm_pred(Xs):
        return [p * target_std for p in model.predict(Xs)]

    scores: dict[str, dict[str, dict[str, float]]] = {}
    for split_name, Xs, ys in (("validation", X_va_s, y_va), ("test", X_te_s, y_te)):
        scores[split_name] = {
            "bilstm": evaluate(ys, bilstm_pred(Xs)),
            "ridge": evaluate(ys, ridge.predict(Xs)),
            "persistence": evaluate(ys, persistence_predictions(len(ys))),
        }
    return BenchmarkResult(
        n_closes=len(closes), n_windows=len(X), n_train=len(X_tr),
        n_val=len(X_va), n_test=len(X_te), window=window,
        hidden_dim=hidden_dim, epochs=epochs, seed=seed,
        train_loss_history=history, scores=scores)
