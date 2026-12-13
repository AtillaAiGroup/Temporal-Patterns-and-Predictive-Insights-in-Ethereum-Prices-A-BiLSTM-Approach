import math

import pytest

from eth_bilstm.data import synthetic_closes
from eth_bilstm.features import (
    FEATURE_NAMES, StandardScaler, compute_features, make_windows)


def test_feature_rows_are_causal():
    """Truncating the future must not change earlier feature rows."""
    closes = synthetic_closes(200, seed=1)
    full_rows, full_idx = compute_features(closes)
    trunc_rows, trunc_idx = compute_features(closes[:150])
    # Every row available in the truncated series is identical in the full one.
    full_by_idx = dict(zip(full_idx, full_rows))
    for idx, row in zip(trunc_idx, trunc_rows):
        assert row == pytest.approx(full_by_idx[idx])
    assert all(len(r) == len(FEATURE_NAMES) for r in full_rows)


def test_windows_target_is_next_return():
    closes = synthetic_closes(200, seed=2)
    rows, idx = compute_features(closes)
    X, y, ends = make_windows(rows, idx, closes, window=10)
    assert len(X) == len(y) == len(ends)
    assert all(len(seq) == 10 for seq in X)
    for target, end in zip(y, ends):
        assert target == pytest.approx(math.log(closes[end + 1] / closes[end]))
    # Windows are in chronological order.
    assert ends == sorted(ends)


def test_scaler_uses_training_statistics_only():
    train = [[[1.0, 10.0], [3.0, 20.0]], [[5.0, 30.0], [7.0, 40.0]]]
    scaler = StandardScaler().fit(train)
    assert scaler.mean == pytest.approx([4.0, 25.0])
    out = scaler.transform([[[4.0, 25.0]]])
    assert out[0][0] == pytest.approx([0.0, 0.0])
    with pytest.raises(ValueError):
        StandardScaler().transform(train)


def test_feature_input_validation():
    with pytest.raises(ValueError):
        compute_features([100.0] * 10)
    with pytest.raises(ValueError):
        compute_features([100.0] * 40 + [-1.0])
