"""Run the hybrid CNN-LSTM stock forecasting pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping

from config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    MODEL_DIR,
    N_FORECAST_DAYS,
    OUTPUT_DIR,
    PERIOD,
    TICKER,
    TOP_NEWS,
)
from src.data import download_and_engineer_features
from src.evaluate import evaluate_and_plot
from src.explain import StockXAI
from src.model import build_cnn_lstm
from src.plots import perform_eda
from src.preprocess import preprocess_data
from src.sentiment import predict_with_sentiment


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
    show = not args.no_show
    output_dir = Path(OUTPUT_DIR)
    model_dir = Path(MODEL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.ticker} ({args.period})...")
    df = download_and_engineer_features(args.ticker, args.period)

    if not args.skip_eda:
        perform_eda(df, args.ticker, output_dir, show=show)

    X_train, y_train, X_test, y_test, scaler, feature_cols, target_idx = preprocess_data(df)
    model = build_cnn_lstm((X_train.shape[1], X_train.shape[2]))
    model.summary()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)],
    )

    model_path = model_dir / f"{args.ticker}_cnn_lstm.keras"
    model.save(model_path)
    print(f"Saved model: {model_path}")

    if not args.skip_xai:
        xai = StockXAI(model, X_train, X_test, y_test, scaler, feature_cols, target_idx, args.ticker)
        xai.explain_single_prediction(output_dir, day_index=19, show=show)
        xai.shap_feature_importance(output_dir, show=show)

    evaluate_and_plot(
        model,
        history,
        X_test,
        y_test,
        scaler,
        feature_cols,
        target_idx,
        args.ticker,
        output_dir,
        show=show,
    )

    if not args.skip_sentiment:
        predict_with_sentiment(
            model=model,
            df=df,
            scaler=scaler,
            feature_cols=feature_cols,
            target_idx=target_idx,
            ticker=args.ticker,
            n_days=N_FORECAST_DAYS,
            top_news=TOP_NEWS,
        )


if __name__ == "__main__":
    main()
