"""A Long Short-Term Memory (LSTM) layer implemented from scratch.

Standard library only.  The implementation favours clarity and exact,
gradient-checked backpropagation through time (BPTT) over speed: every
gate equation is written out explicitly so the code can be read next to
the equations in ``docs/theory.md``.

Gate order in the packed parameter matrices is ``[i, f, g, o]``:

    i_t = sigmoid(W_i [x_t; h_{t-1}] + b_i)     input gate
    f_t = sigmoid(W_f [x_t; h_{t-1}] + b_f)     forget gate
    g_t = tanh   (W_g [x_t; h_{t-1}] + b_g)     candidate cell content
    o_t = sigmoid(W_o [x_t; h_{t-1}] + b_o)     output gate
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class Parameter:
    """A named parameter tensor (matrix or vector) with its gradient.

    ``data`` is a list of rows for a matrix, or a flat list for a vector.
    ``grad`` always has exactly the same shape as ``data``.
    """

    name: str
    data: list
    grad: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.grad:
            self.grad = zeros_like(self.data)

    def zero_grad(self) -> None:
        self.grad = zeros_like(self.data)


def zeros_like(data: list) -> list:
    if data and isinstance(data[0], list):
        return [[0.0] * len(row) for row in data]
    return [0.0] * len(data)


def _xavier_matrix(rows: int, cols: int, rng: random.Random) -> list[list[float]]:
    limit = math.sqrt(6.0 / (rows + cols))
    return [[rng.uniform(-limit, limit) for _ in range(cols)] for _ in range(rows)]


class LSTM:
    """One LSTM layer: sequence in, sequence of hidden states out."""

    def __init__(self, input_dim: int, hidden_dim: int, rng: random.Random,
                 name: str = "lstm") -> None:
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.name = name
        # Packed gates: W is (4H) x (D + H), b is (4H,).
        self.W = Parameter(f"{name}.W",
                           _xavier_matrix(4 * hidden_dim, input_dim + hidden_dim, rng))
        bias = [0.0] * (4 * hidden_dim)
        # Forget-gate bias of 1.0 (Jozefowicz et al., 2015) helps the cell
        # remember across long spans early in training.
        for j in range(hidden_dim, 2 * hidden_dim):
            bias[j] = 1.0
        self.b = Parameter(f"{name}.b", bias)
        self._cache: list[dict] = []

    def parameters(self) -> list[Parameter]:
        return [self.W, self.b]

    def forward(self, sequence: list[list[float]]) -> list[list[float]]:
        """Run the layer over ``sequence`` (T x D); return hidden states (T x H)."""
        H, D = self.hidden_dim, self.input_dim
        W, b = self.W.data, self.b.data
        h = [0.0] * H
        c = [0.0] * H
        self._cache = []
        outputs: list[list[float]] = []
        for x in sequence:
            if len(x) != D:
                raise ValueError(f"expected input dim {D}, got {len(x)}")
            concat = x + h
            z = [b[r] + sum(w * v for w, v in zip(W[r], concat))
                 for r in range(4 * H)]
            i = [sigmoid(z[j]) for j in range(H)]
            f = [sigmoid(z[H + j]) for j in range(H)]
            g = [math.tanh(z[2 * H + j]) for j in range(H)]
            o = [sigmoid(z[3 * H + j]) for j in range(H)]
            c_prev, h_prev = c, h
            c = [f[j] * c_prev[j] + i[j] * g[j] for j in range(H)]
            tanh_c = [math.tanh(v) for v in c]
            h = [o[j] * tanh_c[j] for j in range(H)]
            self._cache.append({
                "x": list(x), "h_prev": h_prev, "c_prev": c_prev,
                "i": i, "f": f, "g": g, "o": o, "c": c, "tanh_c": tanh_c,
            })
            outputs.append(list(h))
        return outputs

    def backward(self, d_outputs: list[list[float]]) -> list[list[float]]:
        """BPTT. ``d_outputs[t]`` is dL/dh_t; returns dL/dx_t for each t.

        Gradients are *accumulated* into ``self.W.grad`` / ``self.b.grad``;
        call ``zero_grad`` (via the model) before each optimisation step.
        Must be called after :meth:`forward` with the same sequence length.
        """
        H, D = self.hidden_dim, self.input_dim
        if len(d_outputs) != len(self._cache):
            raise ValueError("d_outputs length must match the forward sequence")
        W = self.W.data
        dW, db = self.W.grad, self.b.grad
        dh_next = [0.0] * H
        dc_next = [0.0] * H
        d_inputs: list[list[float]] = [[0.0] * D for _ in self._cache]
        for t in range(len(self._cache) - 1, -1, -1):
            cache = self._cache[t]
            i, f, g, o = cache["i"], cache["f"], cache["g"], cache["o"]
            c_prev, tanh_c = cache["c_prev"], cache["tanh_c"]
            dh = [d_outputs[t][j] + dh_next[j] for j in range(H)]
            do = [dh[j] * tanh_c[j] for j in range(H)]
            dc = [dh[j] * o[j] * (1.0 - tanh_c[j] * tanh_c[j]) + dc_next[j]
                  for j in range(H)]
            di = [dc[j] * g[j] for j in range(H)]
            df = [dc[j] * c_prev[j] for j in range(H)]
            dg = [dc[j] * i[j] for j in range(H)]
            dc_next = [dc[j] * f[j] for j in range(H)]
            # Through the gate nonlinearities.
            dz = [0.0] * (4 * H)
            for j in range(H):
                dz[j] = di[j] * i[j] * (1.0 - i[j])
                dz[H + j] = df[j] * f[j] * (1.0 - f[j])
                dz[2 * H + j] = dg[j] * (1.0 - g[j] * g[j])
                dz[3 * H + j] = do[j] * o[j] * (1.0 - o[j])
            concat = cache["x"] + cache["h_prev"]
            d_concat = [0.0] * (D + H)
            for r in range(4 * H):
                dzr = dz[r]
                if dzr == 0.0:
                    continue
                db[r] += dzr
                dW_row, W_row = dW[r], W[r]
                for k in range(D + H):
                    dW_row[k] += dzr * concat[k]
                    d_concat[k] += W_row[k] * dzr
            d_inputs[t] = d_concat[:D]
            dh_next = d_concat[D:]
        return d_inputs
