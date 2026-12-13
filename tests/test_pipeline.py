import math

from eth_bilstm.data import synthetic_closes
from eth_bilstm.pipeline import chronological_split, run_benchmark


def test_chronological_split_preserves_order():
    X = list(range(100))
    y = list(range(100))
    (x_tr, _), (x_va, _), (x_te, _) = chronological_split(X, y)
    assert len(x_tr) == 70 and len(x_va) == 15 and len(x_te) == 15
    assert max(x_tr) < min(x_va) < min(x_te) or max(x_va) < min(x_te)
    assert x_tr + x_va + x_te == X


def test_benchmark_end_to_end_small():
    closes = synthetic_closes(320, seed=5)
    result = run_benchmark(closes, window=10, hidden_dim=4, epochs=3, seed=5)
    assert result.n_train + result.n_val + result.n_test == result.n_windows
    for split in ("validation", "test"):
        for model in ("bilstm", "ridge", "persistence"):
            scores = result.scores[split][model]
            assert math.isfinite(scores["mae"]) and scores["mae"] >= 0
            assert math.isfinite(scores["rmse"]) and scores["rmse"] >= scores["mae"] - 1e-9
            assert 0.0 <= scores["directional_accuracy"] <= 1.0
    # Training loss is recorded per epoch and finite.
    assert len(result.train_loss_history) == 3
    assert all(math.isfinite(v) for v in result.train_loss_history)


def test_training_reduces_loss():
    closes = synthetic_closes(420, seed=9)
    result = run_benchmark(closes, window=10, hidden_dim=6, epochs=12, seed=9)
    assert result.train_loss_history[-1] < result.train_loss_history[0]
