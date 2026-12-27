"""Run the hybrid CNN-LSTM stock forecasting pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os

from config import PERIOD, TICKER
from src.pipeline import run_forecast, run_pipeline
from src.registry import validate_ticker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the hybrid CNN-LSTM stock model.")
    parser.add_argument("--ticker", default=TICKER, help="Yahoo Finance ticker, default AAPL")
    parser.add_argument("--period", default=PERIOD, help="History window, default 5y")
    parser.add_argument("--skip-eda", action="store_true", help="Skip exploratory charts")
    parser.add_argument("--skip-xai", action="store_true", help="Skip SHAP and single-prediction plots")
    parser.add_argument("--skip-sentiment", action="store_true", help="Skip news sentiment and Ollama")
    parser.add_argument("--no-show", action="store_true", help="Save charts without opening plot windows")
    parser.add_argument("--forecast", action="store_true", help="Load the cached champion instead of retraining")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logger = logging.getLogger("cnn_lstm.cli")
    args = parse_args()
    ticker = validate_ticker(args.ticker)
    if args.no_show:
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")

    if args.forecast:
        result = run_forecast(
            ticker=ticker,
            period=args.period,
            skip_sentiment=args.skip_sentiment,
            fetch_news=not args.skip_sentiment,
        )
        logger.info("Cached forecast ready for %s", result["ticker"])
        logger.info(
            "%s",
            json.dumps(
                {
                    "ticker": result["ticker"],
                    "champion": result["champion"],
                    "forecast": result["forecast"]["predictions"],
                },
                indent=2,
            ),
        )
        return

    run_pipeline(
        ticker=ticker,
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
