"""Train or load a champion model and return chart-ready results."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np

from config import (
    ALLOWED_PERIODS,
    FEATURE_COLS,
    MODEL_DIR,
    N_FORECAST_DAYS,
    OUTPUT_DIR,
    PERIOD,
    RANDOM_SEED,
    TARGET_COL,
    TOP_NEWS,
    TRAIN_FRACTION,
    WINDOW_SIZE,
)
from src.baselines import (
    drift_returns,
    fit_gbdt,
    fit_ridge,
    frame_before_holdout,
    persistence_returns,
    predict_sklearn_returns,
    run_sklearn_walk_forward,
    select_champion,
)
from src.data import download_and_engineer_features
from src.evaluate import build_past_payload, evaluate_and_plot, round_metrics, score_return_predictions
from src.explain import StockXAI
from src.features import feature_hash
from src.plots import build_eda_payload, perform_eda
from src.preprocess import make_windows, preprocess_data, split_sample_bounds
from src.registry import load_registry, save_registry, validate_ticker
from src.sentiment import build_sentiment_report, predict_next_days, print_sentiment_report

logger = logging.getLogger("cnn_lstm.pipeline")
ProgressFn = Callable[[str, int, str], None]


def _notify(progress: ProgressFn | None, stage: str, percent: int, detail: str) -> None:
    if progress:
        progress(stage, percent, detail)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and TensorFlow for more repeatable training."""
    import random

    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _validate_request(ticker: str, period: str) -> tuple[str, str]:
    ticker = validate_ticker(ticker)
    period = period.strip().lower()
    if period not in ALLOWED_PERIODS:
        raise ValueError(
            f"Period {period!r} is too short for the embargoed split. Use 2y, 5y, 10y, or max."
        )
    return ticker, period


def _champion_returns(champion: str, model, windows: np.ndarray, train_returns) -> np.ndarray:
    if champion == "persistence":
        return persistence_returns(len(windows))
    if champion == "drift":
        return drift_returns(train_returns, len(windows))
    if champion in {"ridge", "gbdt"}:
        return predict_sklearn_returns(model, windows)
    from src.model import predict_cnn_returns

    return predict_cnn_returns(model, windows)


def _calibration_residuals(df, split, champion: str, model) -> np.ndarray:
    """Score residuals on the unused post-train embargo, not the CNN early-stopping slice."""
    features = df[list(FEATURE_COLS)]
    scaled = split.scaler.transform(features)
    target = df[TARGET_COL].to_numpy(dtype=float)
    windows, returns, _ = make_windows(scaled, target, WINDOW_SIZE)
    train_slice, val_slice, _ = split_sample_bounds(len(returns))
    cal_slice = slice(train_slice.stop, val_slice.start)
    if cal_slice.stop - cal_slice.start < 1:
        raise ValueError("Need an unused embargo slice to calibrate residual bands.")
    y_pred = _champion_returns(champion, model, windows[cal_slice], split.y_train)
    return np.asarray(returns[cal_slice], dtype=float) - np.asarray(y_pred, dtype=float)


def _fit_champion(champion: str, split):
    history = None
    model = None
    if champion == "ridge":
        model = fit_ridge(split.X_train, split.y_train)
    elif champion == "gbdt":
        model = fit_gbdt(split.X_train, split.y_train)
    elif champion == "cnn_lstm":
        from tensorflow.keras.callbacks import EarlyStopping

        from config import EARLY_STOPPING_PATIENCE, EPOCHS
        from src.model import fit_cnn_lstm

        model, history = fit_cnn_lstm(
            split.X_train,
            split.y_train,
            split.X_val,
            split.y_val,
            epochs=EPOCHS,
            verbose=0,
            callbacks=[EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)],
        )
    return model, history


def _forecast_payload(
    champion,
    model,
    df,
    scaler,
    residuals,
    ticker: str,
    skip_sentiment: bool,
    train_returns,
    verbose: bool,
) -> dict:
    if not skip_sentiment:
        report = build_sentiment_report(
            champion=champion,
            model=model,
            df=df,
            scaler=scaler,
            feature_cols=list(FEATURE_COLS),
            residuals=residuals,
            ticker=ticker,
            n_days=N_FORECAST_DAYS,
            top_news=TOP_NEWS,
            fetch_news=True,
            train_returns=train_returns,
        )
        if verbose:
            print_sentiment_report(ticker, report)
        return report

    predictions = predict_next_days(
        champion,
        model,
        df,
        scaler,
        list(FEATURE_COLS),
        residuals,
        ticker,
        N_FORECAST_DAYS,
        train_returns=train_returns,
    )
    return {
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
        "agreement": "sidecar",
        "sidecar": True,
        "news_role": "dated context and risk tone, not a second price forecast",
    }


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
    """Download, compare baselines, cache a champion, and score one ticker."""
    if not show:
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")

    output_dir = Path(OUTPUT_DIR)
    model_dir = Path(MODEL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    ticker, period = _validate_request(ticker, period)
    set_seeds()
    _notify(progress, "download", 4, f"Downloading {ticker} ({period})")
    logger.info("Downloading %s (%s)", ticker, period)
    df = download_and_engineer_features(ticker, period)

    eda = None
    if not skip_eda:
        _notify(progress, "eda", 10, "Building exploratory charts")
        eda = build_eda_payload(df)
        if save_artifacts:
            perform_eda(df, ticker, output_dir, show=show)

    _notify(progress, "preprocess", 14, "Scaling return features and building 30-day windows")
    split = preprocess_data(df)
    wf_df = frame_before_holdout(df)
    _notify(progress, "walk_forward", 18, "Comparing persistence, drift, Ridge, GBDT, and CNN-LSTM")
    walk_forward = run_sklearn_walk_forward(wf_df)
    from src.model import run_cnn_walk_forward

    walk_forward["cnn_lstm"] = run_cnn_walk_forward(wf_df)
    champion = select_champion(walk_forward)
    logger.info("Walk-forward champion for %s: %s", ticker, champion)

    _notify(progress, "training", 55, f"Fitting champion model ({champion})")
    model, history = _fit_champion(champion, split)

    test_dates = df.index[split.test_target_idx]
    prev_close = split.close[split.test_target_idx - 1]
    train_close = split.close[: int(split.train_target_idx[-1]) + 1]
    y_pred = _champion_returns(champion, model, split.X_test, split.y_train)
    residuals = _calibration_residuals(df, split, champion, model)
    drift_mean = float(np.mean(split.y_train)) if len(split.y_train) else 0.0
    scored = score_return_predictions(split.y_test, y_pred, prev_close, train_close)
    metrics = scored["metrics"]
    metrics["champion"] = champion

    single_day = None
    shap_importance = None
    if not skip_xai and champion != "persistence" and champion != "drift" and model is not None:
        xai = StockXAI(
            model,
            split.X_train,
            split.X_test,
            split.y_test,
            prev_close,
            residuals,
            ticker=ticker,
            champion=champion,
            feature_cols=split.feature_cols,
        )
        day_index = min(19, len(split.X_test) - 1)
        day_date = test_dates[day_index].strftime("%Y-%m-%d") if len(test_dates) > day_index else None
        _notify(progress, "explain", 72, f"Explaining test day {day_index}")
        single_day = xai.compute_single_prediction(day_index=day_index, date=day_date)
        if save_artifacts:
            xai.explain_single_prediction(output_dir, day_index=day_index, show=show, date=day_date)
        if champion == "cnn_lstm":
            _notify(progress, "shap", 78, "Computing SHAP feature importance")
            shap_importance = xai.compute_shap_importance()
            if save_artifacts:
                xai.shap_feature_importance(output_dir, show=show)

    if save_artifacts:
        evaluate_and_plot(
            scored["actual"],
            scored["predicted"],
            prev_close,
            train_close,
            ticker,
            output_dir,
            history=history,
            show=show,
            dates=test_dates,
            period=period,
        )
        save_registry(
            ticker,
            {
                "ticker": ticker,
                "period": period,
                "champion": champion,
                "seed": RANDOM_SEED,
                "data_cutoff": df.index[-1].strftime("%Y-%m-%d"),
                "feature_hash": feature_hash(),
                "feature_cols": list(FEATURE_COLS),
                "window_size": WINDOW_SIZE,
                "target": TARGET_COL,
                "drift_mean": drift_mean,
                "metrics": round_metrics({k: v for k, v in metrics.items() if k != "champion"}),
                "walk_forward": {
                    name: round_metrics(values) for name, values in walk_forward.items()
                },
            },
            split.scaler,
            residuals,
            model=model,
            model_dir=model_dir,
        )
        logger.info("Saved champion registry for %s", ticker)
    else:
        logger.info("Champion: %s", champion)
        logger.info("R2 Score: %.4f", metrics["r2"])
        logger.info("MAPE: %.2f%%", metrics["mape"])
        logger.info("Average price error: %.2f", metrics["mae"])
        logger.info("Directional Accuracy: %.2f%%", metrics["directional_accuracy"])
        logger.info("Persistence MAE: %.2f", metrics["persistence_mae"])
        logger.info("Skill vs persistence: %.4f", metrics["skill_vs_persistence"])

    _notify(progress, "forecast", 94, f"Forecasting the next {N_FORECAST_DAYS} trading days")
    sentiment = _forecast_payload(
        champion,
        model,
        df,
        split.scaler,
        residuals,
        ticker,
        skip_sentiment,
        split.y_train,
        verbose=bool(verbose_train),
    )

    loss = {"train": [], "val": []}
    if history is not None:
        loss = {
            "train": [round(float(value), 6) for value in history.history["loss"]],
            "val": [round(float(value), 6) for value in history.history.get("val_loss", [])],
        }

    _notify(progress, "done", 100, "Finished")
    rounded = round_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    rounded["champion"] = champion
    return {
        "ticker": ticker,
        "period": period,
        "window_size": WINDOW_SIZE,
        "train_fraction": TRAIN_FRACTION,
        "champion": champion,
        "walk_forward": {name: round_metrics(values) for name, values in walk_forward.items()},
        "last_close": round(float(df["Close"].iloc[-1]), 2),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "metrics": rounded,
        "loss": loss,
        "past": build_past_payload(test_dates, scored["actual"], scored["predicted"]),
        "eda": eda,
        "shap": shap_importance,
        "single_day": single_day,
        "forecast": sentiment,
        "disclaimer": "This is a learning project, not investment advice.",
    }


def run_forecast(
    ticker: str,
    period: str | None = None,
    skip_sentiment: bool = False,
    fetch_news: bool = True,
) -> dict:
    """Load a cached champion and forecast without retraining."""
    ticker = validate_ticker(ticker)
    cached = load_registry(ticker)
    metadata = cached["metadata"]
    period = (period or metadata.get("period") or PERIOD).strip().lower()
    ticker, period = _validate_request(ticker, period)
    logger.info("Loading cached %s champion %s", ticker, cached["champion"])
    df = download_and_engineer_features(ticker, period)
    residuals = cached["residuals"]
    if cached["champion"] == "drift":
        if "drift_mean" not in metadata:
            raise ValueError("Cached drift champion is missing the training-period mean. Retrain first.")
        train_returns = np.array([float(metadata["drift_mean"])], dtype=float)
    else:
        train_returns = None
    sentiment = _forecast_payload(
        cached["champion"],
        cached["model"],
        df,
        cached["scaler"],
        residuals,
        ticker,
        skip_sentiment or not fetch_news,
        train_returns,
        verbose=False,
    )
    return {
        "ticker": ticker,
        "period": period,
        "champion": cached["champion"],
        "cached": True,
        "data_cutoff": metadata.get("data_cutoff"),
        "feature_hash": metadata.get("feature_hash"),
        "metrics": metadata.get("metrics"),
        "walk_forward": metadata.get("walk_forward"),
        "last_close": round(float(df["Close"].iloc[-1]), 2),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "forecast": sentiment,
        "disclaimer": "This is a learning project, not investment advice.",
    }
