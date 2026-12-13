import math

import pytest

from eth_bilstm.baselines import RidgeRegressor, persistence_predictions
from eth_bilstm.data import load_csv_closes, synthetic_closes
from eth_bilstm.metrics import directional_accuracy, mae, rmse


def test_synthetic_series_is_seeded_and_positive():
    a = synthetic_closes(300, seed=42)
    b = synthetic_closes(300, seed=42)
    c = synthetic_closes(300, seed=43)
    assert a == b and a != c
    assert all(v > 0 for v in a)
    # Daily log-returns are crypto-scale, not absurd.
    rets = [math.log(a[i] / a[i - 1]) for i in range(1, len(a))]
    assert max(abs(r) for r in rets) < 0.6
    with pytest.raises(ValueError):
        synthetic_closes(1)


def test_csv_loader(tmp_path):
    path = tmp_path / "eth.csv"
    rows = ["date,open,Close,volume"] + [
        f"2024-01-{i % 28 + 1:02d},100,{100 + i},10" for i in range(60)]
    path.write_text("\n".join(rows))
    closes = load_csv_closes(path)
    assert len(closes) == 60 and closes[0] == 100.0

    bad = tmp_path / "bad.csv"
    bad.write_text("date,price\n2024-01-01,100\n")
    with pytest.raises(ValueError, match="close"):
        load_csv_closes(bad)

    neg = tmp_path / "neg.csv"
    neg.write_text("close\n" + "\n".join(["100"] * 55 + ["-5"]))
    with pytest.raises(ValueError, match="positive"):
        load_csv_closes(neg)


def test_ridge_recovers_linear_relationship():
    # y = 2*x_last_feature0 - 1  (window of 2 steps, 1 feature)
    X = [[[float(i)], [float(i + 1)]] for i in range(30)]
    y = [2.0 * seq[-1][0] - 1.0 for seq in X]
    ridge = RidgeRegressor(lam=1e-6).fit(X, y)
    preds = ridge.predict(X)
    assert mae(y, preds) < 1e-3
    with pytest.raises(ValueError):
        RidgeRegressor().predict(X)


def test_metrics():
    assert persistence_predictions(3) == [0.0, 0.0, 0.0]
    assert mae([1.0, -1.0], [0.0, 0.0]) == pytest.approx(1.0)
    assert rmse([3.0, 4.0], [0.0, 0.0]) == pytest.approx(math.sqrt(12.5))
    # Persistence predicts no direction: honest 0.0.
    assert directional_accuracy([0.1, -0.2], [0.0, 0.0]) == 0.0
    assert directional_accuracy([0.1, -0.2, 0.3], [0.5, -0.1, -0.2]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        mae([1.0], [1.0, 2.0])
