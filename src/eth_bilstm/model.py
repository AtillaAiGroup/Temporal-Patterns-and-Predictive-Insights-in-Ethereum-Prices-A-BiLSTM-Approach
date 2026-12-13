"""Bidirectional LSTM regressor with an Adam optimiser (from scratch)."""
from __future__ import annotations

import math
import random

from .lstm import LSTM, Parameter


class BiLSTMRegressor:
    """Sequence-to-one regressor.

    A forward LSTM reads the window left-to-right and a second LSTM reads
    it right-to-left.  The representation is the concatenation of the
    forward layer's final hidden state (which has seen the whole window,
    most recently its end) and the backward layer's final hidden state
    (which has seen the whole window, most recently its start).  A linear
    head maps that ``2H`` vector to a scalar prediction.

    Note on "bidirectional" and leakage: both directions only ever see
    the input window, which ends strictly before the predicted step.
    Bidirectionality here is over *past* observations only; it does not
    peek at the future being predicted.  See ``docs/leakage.md``.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 8, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.forward_lstm = LSTM(input_dim, hidden_dim, rng, name="fwd")
        self.backward_lstm = LSTM(input_dim, hidden_dim, rng, name="bwd")
        limit = math.sqrt(6.0 / (2 * hidden_dim + 1))
        self.head_w = Parameter(
            "head.w", [rng.uniform(-limit, limit) for _ in range(2 * hidden_dim)])
        self.head_b = Parameter("head.b", [0.0])
        self._repr: list[float] = []

    def parameters(self) -> list[Parameter]:
        return (self.forward_lstm.parameters()
                + self.backward_lstm.parameters()
                + [self.head_w, self.head_b])

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def predict_one(self, sequence: list[list[float]]) -> float:
        if not sequence:
            raise ValueError("sequence must not be empty")
        fwd = self.forward_lstm.forward(sequence)
        bwd = self.backward_lstm.forward(list(reversed(sequence)))
        self._repr = fwd[-1] + bwd[-1]
        return (sum(w * v for w, v in zip(self.head_w.data, self._repr))
                + self.head_b.data[0])

    def loss_and_backward(self, sequence: list[list[float]], target: float,
                          scale: float = 1.0) -> float:
        """Squared-error loss for one sample; accumulate gradients.

        ``scale`` multiplies the gradient (use ``1/batch_size`` for a
        mean-over-batch objective).  Returns the unscaled squared error.
        """
        pred = self.predict_one(sequence)
        err = pred - target
        d_pred = 2.0 * err * scale
        for j, v in enumerate(self._repr):
            self.head_w.grad[j] += d_pred * v
        self.head_b.grad[0] += d_pred
        d_repr = [d_pred * w for w in self.head_w.data]
        H, T = self.hidden_dim, len(sequence)
        d_fwd = [[0.0] * H for _ in range(T)]
        d_fwd[-1] = d_repr[:H]
        self.forward_lstm.backward(d_fwd)
        d_bwd = [[0.0] * H for _ in range(T)]
        d_bwd[-1] = d_repr[H:]
        self.backward_lstm.backward(d_bwd)
        return err * err

    def predict(self, sequences: list[list[list[float]]]) -> list[float]:
        return [self.predict_one(s) for s in sequences]


class Adam:
    """Adam optimiser (Kingma & Ba, 2015) over a list of Parameters."""

    def __init__(self, parameters: list[Parameter], lr: float = 0.01,
                 beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8) -> None:
        self.parameters = parameters
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self._m = {id(p): _zeros(p.data) for p in parameters}
        self._v = {id(p): _zeros(p.data) for p in parameters}

    def step(self) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bias1 = 1.0 - b1 ** self.t
        bias2 = 1.0 - b2 ** self.t
        for p in self.parameters:
            m, v = self._m[id(p)], self._v[id(p)]
            _adam_update(p.data, p.grad, m, v, self.lr, b1, b2,
                         bias1, bias2, self.eps)


def _zeros(data: list) -> list:
    if data and isinstance(data[0], list):
        return [[0.0] * len(row) for row in data]
    return [0.0] * len(data)


def _adam_update(data, grad, m, v, lr, b1, b2, bias1, bias2, eps) -> None:
    if data and isinstance(data[0], list):
        for r in range(len(data)):
            _adam_update(data[r], grad[r], m[r], v[r], lr, b1, b2,
                         bias1, bias2, eps)
        return
    for j in range(len(data)):
        g = grad[j]
        m[j] = b1 * m[j] + (1.0 - b1) * g
        v[j] = b2 * v[j] + (1.0 - b2) * g * g
        m_hat = m[j] / bias1
        v_hat = v[j] / bias2
        data[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)


def clip_grad_norm(parameters: list[Parameter], max_norm: float) -> float:
    """Clip the global gradient norm; return the pre-clip norm."""
    total = 0.0
    for p in parameters:
        total += _sum_squares(p.grad)
    norm = math.sqrt(total)
    if norm > max_norm and norm > 0.0:
        factor = max_norm / norm
        for p in parameters:
            _scale(p.grad, factor)
    return norm


def _sum_squares(data: list) -> float:
    if data and isinstance(data[0], list):
        return sum(_sum_squares(row) for row in data)
    return sum(v * v for v in data)


def _scale(data: list, factor: float) -> None:
    if data and isinstance(data[0], list):
        for row in data:
            _scale(row, factor)
    else:
        for j in range(len(data)):
            data[j] *= factor
