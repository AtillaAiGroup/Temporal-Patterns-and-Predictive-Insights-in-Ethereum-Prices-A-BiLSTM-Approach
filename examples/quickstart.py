"""Quickstart: benchmark BiLSTM vs ridge vs persistence on synthetic data.

Run from the repository root after ``pip install -e .``::

    python examples/quickstart.py

The series is synthetic (regime-switching GBM with volatility clustering),
not real Ethereum market data.  Research/education only -- not financial
advice.  To use real data, replace ``synthetic_closes`` with
``load_csv_closes("your_eth_daily.csv")`` (CSV with a ``close`` column).
"""
from eth_bilstm import run_benchmark, synthetic_closes


def main() -> None:
    closes = synthetic_closes(n=900, seed=42)
    print(f"Synthetic closes: n={len(closes)}, "
          f"first={closes[0]:.2f}, last={closes[-1]:.2f} (not market data)")
    result = run_benchmark(closes, window=14, hidden_dim=8, epochs=25, seed=42)
    print(f"Windows: train={result.n_train} val={result.n_val} test={result.n_test}")
    print(f"Train loss: {result.train_loss_history[0]:.4f} -> "
          f"{result.train_loss_history[-1]:.4f}")
    for split, models in result.scores.items():
        for name, s in models.items():
            print(f"{split:>10}  {name:<12} MAE={s['mae']:.5f}  "
                  f"RMSE={s['rmse']:.5f}  dir.acc={s['directional_accuracy']:.3f}")


if __name__ == "__main__":
    main()
