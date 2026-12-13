"""Temporal patterns in Ethereum prices: a from-scratch BiLSTM study.

Research and education only -- not financial advice.
"""
from .data import load_csv_closes, synthetic_closes
from .features import FEATURE_NAMES, compute_features, make_windows
from .lstm import LSTM
from .model import Adam, BiLSTMRegressor
from .pipeline import BenchmarkResult, run_benchmark

__version__ = "1.0.0"
__all__ = [
    "Adam", "BenchmarkResult", "BiLSTMRegressor", "FEATURE_NAMES", "LSTM",
    "compute_features", "load_csv_closes", "make_windows", "run_benchmark",
    "synthetic_closes", "__version__",
]
