"""Train the CNN-LSTM pipeline and return chart-ready results."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from tensorflow.keras.callbacks import Callback, EarlyStopping

from config import (
    ALLOWED_PERIODS,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    MODEL_DIR,
    N_FORECAST_DAYS,
    OUTPUT_DIR,
    PERIOD,
    RANDOM_SEED,
    TOP_NEWS,
    TRAIN_FRACTION,
    WINDOW_SIZE,
)
from src.data import download_and_engineer_features
from src.evaluate import build_past_payload, evaluate_and_plot, round_metrics, score_predictions
from src.explain import StockXAI
from src.model import build_cnn_lstm
from src.plots import build_eda_payload, perform_eda
from src.preprocess import preprocess_data
from src.sentiment import build_sentiment_report, print_sentiment_report

ProgressFn = Callable[[str, int, str], None]


class EpochProgress(Callback):
    """Forward Keras epoch updates to the job progress callback."""

    def __init__(self, progress: ProgressFn | None, total_epochs: int):
        super().__init__()
        self.progress = progress
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        if not self.progress:
            return
        pct = 18 + int(50 * (epoch + 1) / max(self.total_epochs, 1))
        val_loss = None if logs is None else logs.get("val_loss")
        detail = f"Epoch {epoch + 1}/{self.total_epochs}"
        if val_loss is not None:
            detail += f" · val loss {val_loss:.4f}"
        self.progress("training", min(pct, 68), detail)


def _notify(progress: ProgressFn | None, stage: str, percent: int, detail: str) -> None:
    if progress:
        progress(stage, percent, detail)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and TensorFlow for more repeatable training."""
    import random

    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def run_pipeline(
    ticker: str,
    period: str = PERIOD,
    skip_eda: bool = False,
    skip_xai: bool = False,
    skip_sentiment: bool = False,
    show: bool = False,
    save_artifacts: bool = True,
    verbose_train: int = 1,
    progress: ProgressFn | None = None,
) -> dict:
    """Download, train, explain, and score one ticker. Always trains a fresh model."""
    if not show:
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")

    output_dir = Path(OUTPUT_DIR)
    model_dir = Path(MODEL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    ticker = ticker.upper().strip()
    period = period.strip().lower()
    if period not in ALLOWED_PERIODS:
        raise ValueError(
            f"Period {period!r} is too short for the embargoed split. Use 2y, 5y, 10y, or max."
        )
    set_seeds()
    _notify(progress, "download", 4, f"Downloading {ticker} ({period})")
    print(f"Downloading {ticker} ({period})...")
    df = download_and_engineer_features(ticker, period)

    eda = None
    if not skip_eda:
        _notify(progress, "eda", 10, "Building exploratory charts")
        eda = build_eda_payload(df)
        if save_artifacts:
            perform_eda(df, ticker, output_dir, show=show)

    _notify(progress, "preprocess", 14, "Scaling features and building 30-day windows")
    split = preprocess_data(df)
    X_train, y_train = split.X_train, split.y_train
    X_val, y_val = split.X_val, split.y_val
    X_test, y_test = split.X_test, split.y_test
    scaler, feature_cols, target_idx = split.scaler, split.feature_cols, split.target_idx
    model = build_cnn_lstm((X_train.shape[1], X_train.shape[2]))
    if verbose_train:
        model.summary()

    _notify(progress, "training", 18, "Training a new CNN-LSTM model")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        EpochProgress(progress, EPOCHS),
    ]
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=verbose_train,
        callbacks=callbacks,
    )

    model_path = model_dir / f"{ticker}_cnn_lstm.keras"
    if save_artifacts:
        model.save(model_path)
        print(f"Saved model: {model_path}")

    test_dates = df.index[split.test_target_idx]
    close = df["Close"].to_numpy()
    prev_close = close[split.test_target_idx - 1]
    train_close = close[: int(split.train_target_idx[-1]) + 1]
    single_day = None
    shap_importance = None
    if not skip_xai:
        xai = StockXAI(model, X_train, X_test, y_test, scaler, feature_cols, target_idx, ticker)
        day_index = min(19, len(X_test) - 1)
        day_date = test_dates[day_index].strftime("%Y-%m-%d") if len(test_dates) > day_index else None
        _notify(progress, "explain", 72, f"Explaining test day {day_index}")
        single_day = xai.compute_single_prediction(day_index=day_index, date=day_date)
        if save_artifacts:
            xai.explain_single_prediction(output_dir, day_index=day_index, show=show, date=day_date)
        _notify(progress, "shap", 78, "Computing SHAP feature importance")
        shap_importance = xai.compute_shap_importance()
        if save_artifacts:
            xai.shap_feature_importance(output_dir, show=show)

    _notify(progress, "evaluate", 90, "Scoring past test-day predictions")
    scored = score_predictions(
        model, X_test, y_test, scaler, feature_cols, target_idx, prev_close, train_close
    )
    metrics = scored["metrics"]
    if save_artifacts:
        evaluate_and_plot(
            model,
            history,
            X_test,
            y_test,
            scaler,
            feature_cols,
            target_idx,
            ticker,
            output_dir,
            prev_close,
            train_close,
            show=show,
            dates=test_dates,
            period=period,
        )
    else:
        print(f"R2 Score: {metrics['r2']:.4f}")
        print(f"MAPE: {metrics['mape']:.2f}%")
        print(f"Average price error: {metrics['mae']:.2f}")
        print(f"Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
        print(f"Persistence MAE: {metrics['persistence_mae']:.2f}")
        print(f"Skill vs persistence: {metrics['skill_vs_persistence']:.4f}")

    sentiment = None
    if not skip_sentiment:
        _notify(progress, "forecast", 94, f"Forecasting the next {N_FORECAST_DAYS} trading days")
        sentiment = build_sentiment_report(
            model=model,
            df=df,
            scaler=scaler,
            feature_cols=feature_cols,
            target_idx=target_idx,
            ticker=ticker,
            n_days=N_FORECAST_DAYS,
            top_news=TOP_NEWS,
        )
        if verbose_train:
            print_sentiment_report(ticker, sentiment)
    else:
        from src.sentiment import predict_next_days

        _notify(progress, "forecast", 94, f"Forecasting the next {N_FORECAST_DAYS} trading days")
        predictions = predict_next_days(model, df, scaler, feature_cols, target_idx, N_FORECAST_DAYS)
        sentiment = {
            "run_date": None,
            "last_close": round(float(df["Close"].iloc[-1]), 2),
            "last_date": df.index[-1].strftime("%Y-%m-%d"),
            "predictions": predictions,
            "history": [
                {"date": idx.strftime("%Y-%m-%d"), "close": round(float(close), 2)}
                for idx, close in df["Close"].tail(90).items()
            ],
            "articles": [],
            "news_sources": {},
            "vader_overall": None,
            "vader_average": None,
            "llm_verdict": None,
            "agreement": None,
        }

    _notify(progress, "done", 100, "Finished")
    return {
        "ticker": ticker,
        "period": period,
        "window_size": WINDOW_SIZE,
        "train_fraction": TRAIN_FRACTION,
        "last_close": round(float(df["Close"].iloc[-1]), 2),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "metrics": round_metrics(metrics),
        "loss": {
            "train": [round(float(value), 6) for value in history.history["loss"]],
            "val": [round(float(value), 6) for value in history.history["val_loss"]],
        },
        "past": build_past_payload(test_dates, scored["actual"], scored["predicted"]),
        "eda": eda,
        "shap": shap_importance,
        "single_day": single_day,
        "forecast": sentiment,
        "disclaimer": "This is a learning project, not investment advice.",
    }
