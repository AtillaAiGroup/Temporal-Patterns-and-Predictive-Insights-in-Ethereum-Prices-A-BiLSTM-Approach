"""Honest baselines every sequence model must beat before it means anything."""
from __future__ import annotations


def persistence_predictions(n: int) -> list[float]:
    """Naive persistence: predict a zero next log-return (price unchanged).

    This is the random-walk forecast.  On real asset returns it is
    notoriously hard to beat on MAE/RMSE, which is exactly why it is here.
    """
    return [0.0] * n


class RidgeRegressor:
    """Ridge regression on the flattened window, solved in closed form.

    Solves ``(X^T X + lambda I) w = X^T y`` by Gaussian elimination with
    partial pivoting.  An intercept column is added internally and is not
    penalised.
    """

    def __init__(self, lam: float = 1.0) -> None:
        if lam < 0:
            raise ValueError("lam must be non-negative")
        self.lam = lam
        self.weights: list[float] = []

    @staticmethod
    def _flatten(sequences: list[list[list[float]]]) -> list[list[float]]:
        return [[1.0] + [v for row in seq for v in row] for seq in sequences]

    def fit(self, sequences: list[list[list[float]]],
            targets: list[float]) -> "RidgeRegressor":
        X = self._flatten(sequences)
        if not X or len(X) != len(targets):
            raise ValueError("sequences and targets must be non-empty and aligned")
        dim = len(X[0])
        # Normal equations A w = b.
        A = [[0.0] * dim for _ in range(dim)]
        b = [0.0] * dim
        for row, target in zip(X, targets):
            for i in range(dim):
                b[i] += row[i] * target
                Ai, ri = A[i], row[i]
                for j in range(dim):
                    Ai[j] += ri * row[j]
        for i in range(1, dim):  # do not penalise the intercept
            A[i][i] += self.lam
        self.weights = _solve(A, b)
        return self

    def predict(self, sequences: list[list[list[float]]]) -> list[float]:
        if not self.weights:
            raise ValueError("ridge regressor is not fitted")
        return [sum(w * v for w, v in zip(self.weights, row))
                for row in self._flatten(sequences)]


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (A, b are copied)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-12:
            raise ValueError("singular system; increase the ridge penalty")
        M[col], M[pivot] = M[pivot], M[col]
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            if factor != 0.0:
                for k in range(col, n + 1):
                    M[r][k] -= factor * M[col][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        residual = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = residual / M[i][i]
    return x
