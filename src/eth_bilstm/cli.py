"""Command-line interface.

Examples
--------
Benchmark on the bundled synthetic series::

    python -m eth_bilstm benchmark --seed 42 --epochs 25

Benchmark on your own daily closes (CSV with a ``close`` column)::

    python -m eth_bilstm benchmark --csv my_eth_daily.csv

Research/education only.  Nothing here is financial advice.
"""
from __future__ import annotations

import argparse
import json
import sys

from .data import load_csv_closes, synthetic_closes
from .pipeline import run_benchmark


def _format_table(result) -> str:
    lines = [
        f"closes={result.n_closes} windows={result.n_windows} "
        f"train={result.n_train} val={result.n_val} test={result.n_test} "
        f"window={result.window} hidden={result.hidden_dim} epochs={result.epochs}",
        f"train loss (standardised MSE): "
        f"{result.train_loss_history[0]:.4f} -> {result.train_loss_history[-1]:.4f}",
        "",
        f"{'split':<12}{'model':<14}{'MAE':>10}{'RMSE':>10}{'dir.acc':>10}{'n':>7}",
    ]
    for split, models in result.scores.items():
        for name, s in models.items():
            lines.append(
                f"{split:<12}{name:<14}{s['mae']:>10.5f}{s['rmse']:>10.5f}"
                f"{s['directional_accuracy']:>10.3f}{int(s['n']):>7}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eth-bilstm",
        description="BiLSTM next-return forecasting benchmark "
                    "(research/education only, not financial advice).")
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark", help="train and benchmark all models")
    bench.add_argument("--csv", help="CSV file with a 'close' column "
                                     "(default: bundled synthetic series)")
    bench.add_argument("--n", type=int, default=900,
                       help="synthetic series length (default 900)")
    bench.add_argument("--seed", type=int, default=42,
                       help="seed for the synthetic series and training")
    bench.add_argument("--window", type=int, default=14)
    bench.add_argument("--hidden", type=int, default=8)
    bench.add_argument("--epochs", type=int, default=25)
    bench.add_argument("--lr", type=float, default=0.01)
    bench.add_argument("--json", action="store_true",
                       help="print machine-readable JSON instead of a table")
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        try:
            closes = (load_csv_closes(args.csv) if args.csv
                      else synthetic_closes(n=args.n, seed=args.seed))
            result = run_benchmark(closes, window=args.window,
                                   hidden_dim=args.hidden, epochs=args.epochs,
                                   lr=args.lr, seed=args.seed)
        except (ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            payload = result.to_dict()
            payload["data"] = (f"csv:{args.csv}" if args.csv
                               else "synthetic (regime GBM, not market data)")
            print(json.dumps(payload, indent=2))
        else:
            source = args.csv or "synthetic series (NOT real market data)"
            print(f"Data: {source}")
            print(_format_table(result))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
