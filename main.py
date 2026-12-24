"""Run the hybrid CNN-LSTM stock forecasting pipeline."""

from __future__ import annotations

import argparse
import os

from config import PERIOD, TICKER
from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the hybrid CNN-LSTM stock model.")
    parser.add_argument("--ticker", default=TICKER, help="Yahoo Finance ticker, default AAPL")
    parser.add_argument("--period", default=PERIOD, help="History window, default 5y")
    parser.add_argument("--skip-eda", action="store_true", help="Skip exploratory charts")
    parser.add_argument("--skip-xai", action="store_true", help="Skip SHAP and single-prediction plots")
    parser.add_argument("--skip-sentiment", action="store_true", help="Skip news sentiment and Ollama")
    parser.add_argument("--no-show", action="store_true", help="Save charts without opening plot windows")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_show:
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")

    run_pipeline(
        ticker=args.ticker,
        period=args.period,
        skip_eda=args.skip_eda,
        skip_xai=args.skip_xai,
        skip_sentiment=args.skip_sentiment,
        show=not args.no_show,
        save_artifacts=True,
        verbose_train=1,
    )


if __name__ == "__main__":
    main()
