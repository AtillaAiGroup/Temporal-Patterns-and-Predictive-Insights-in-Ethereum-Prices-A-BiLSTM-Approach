"""Numerical gradient check of the full BiLSTM BPTT implementation.

Central differences on every parameter of a small model must match the
analytic gradients from backpropagation through time.  This is the test
that proves the hand-written backward pass is correct.
"""
import random

import pytest

from eth_bilstm.model import BiLSTMRegressor


def _loss(model, seq, target):
    err = model.predict_one(seq) - target
    return err * err


def test_bilstm_gradients_match_numerical():
    rng = random.Random(7)
    seq = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(5)]
    target = 0.35
    model = BiLSTMRegressor(input_dim=3, hidden_dim=4, seed=3)
    model.zero_grad()
    model.loss_and_backward(seq, target)

    eps = 1e-6
    checked = 0
    worst = 0.0
    for param in model.parameters():
        # Flatten (container, index) pairs for matrices and vectors alike.
        slots = []
        if param.data and isinstance(param.data[0], list):
            for r, row in enumerate(param.data):
                for c in range(len(row)):
                    slots.append((param.data[r], param.grad[r], c))
        else:
            for c in range(len(param.data)):
                slots.append((param.data, param.grad, c))
        for data_row, grad_row, idx in slots:
            original = data_row[idx]
            data_row[idx] = original + eps
            loss_plus = _loss(model, seq, target)
            data_row[idx] = original - eps
            loss_minus = _loss(model, seq, target)
            data_row[idx] = original
            numerical = (loss_plus - loss_minus) / (2 * eps)
            analytic = grad_row[idx]
            denom = max(1.0, abs(numerical), abs(analytic))
            worst = max(worst, abs(numerical - analytic) / denom)
            checked += 1
    assert checked > 200  # every parameter really was checked
    assert worst < 1e-5, f"worst relative gradient error {worst:.2e}"


def test_lstm_output_shapes_and_determinism():
    seq = [[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]]
    a = BiLSTMRegressor(2, hidden_dim=3, seed=11)
    b = BiLSTMRegressor(2, hidden_dim=3, seed=11)
    assert a.predict_one(seq) == pytest.approx(b.predict_one(seq))
    with pytest.raises(ValueError):
        a.predict_one([])
    with pytest.raises(ValueError):
        a.predict_one([[1.0, 2.0, 3.0]])
