"""Score forecasts and plot actual vs predicted prices."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

from src.features import reconstruct_closes

logger = logging.getLogger("cnn_lstm.evaluate")


def move_sign(close, prev_close) -> np.ndarray:
    """Return +1 for an up move, -1 for a down move, and 0 for a flat close."""
    return np.sign(np.asarray(close, dtype=float) - np.asarray(prev_close, dtype=float))


def directional_accuracy(y_true, y_pred, prev_close) -> float:
    """Percent of days where predicted and actual moves vs the previous close agree.

    Flat closes (`close == prev_close`) are their own class. A hit requires the
    predicted sign to match the actual sign, including flat == flat.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    previous = np.asarray(prev_close, dtype=float)
    if not (len(truth) == len(pred) == len(previous)):
        raise ValueError("y_true, y_pred, and prev_close must have the same length.")
    return float(np.mean(move_sign(truth, previous) == move_sign(pred, previous)) * 100)


def skill_score(mae_model: float, mae_baseline: float) -> float:
    """Return 1 - MAE_model / MAE_baseline. Positive means the model beat the baseline."""
    if mae_baseline <= 0:
        return 0.0
    return float(1.0 - (mae_model / mae_baseline))


def persistence_forecast(prev_close) -> np.ndarray:
    """Naive forecast: tomorrow's close equals today's close."""
    return np.asarray(prev_close, dtype=float)


def drift_forecast(prev_close, train_close) -> np.ndarray:
    """Random-walk-with-drift forecast using the mean training close change."""
    history = np.asarray(train_close, dtype=float)
    step = float(np.mean(np.diff(history))) if len(history) > 1 else 0.0
    return np.asarray(prev_close, dtype=float) + step


def compute_metrics(y_true, y_pred, prev_close, train_close) -> dict[str, float]:
    """Score price forecasts against persistence and drift baselines."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    previous = np.asarray(prev_close, dtype=float)
    if np.any(truth == 0):
        raise ValueError("MAPE is undefined when an actual close is zero.")

    residuals = truth - pred
    persistence = persistence_forecast(previous)
    drift = drift_forecast(previous, train_close)
    mae = float(mean_absolute_error(truth, pred))
    persistence_mae = float(mean_absolute_error(truth, persistence))
    drift_mae = float(mean_absolute_error(truth, drift))
    return {
        "r2": float(r2_score(truth, pred)),
        "mape": float(np.mean(np.abs(residuals / truth)) * 100),
        "mae": mae,
        "directional_accuracy": directional_accuracy(truth, pred, previous),
        "persistence_mae": persistence_mae,
        "persistence_directional_accuracy": directional_accuracy(truth, persistence, previous),
        "drift_mae": drift_mae,
        "drift_directional_accuracy": directional_accuracy(truth, drift, previous),
        "skill_vs_persistence": skill_score(mae, persistence_mae),
        "skill_vs_drift": skill_score(mae, drift_mae),
    }


def closes_from_predicted_returns(prev_close, log_returns) -> np.ndarray:
    """Rebuild chart prices from previous closes and predicted log returns."""
    return reconstruct_closes(prev_close, log_returns)


def score_return_predictions(y_true_ret, y_pred_ret, prev_close, train_close) -> dict:
    """Return reconstructed prices and headline metrics."""
    y_true = reconstruct_closes(prev_close, y_true_ret)
    y_pred = reconstruct_closes(prev_close, y_pred_ret)
    metrics = compute_metrics(y_true, y_pred, prev_close, train_close)
    return {"metrics": metrics, "actual": y_true, "predicted": y_pred}


def build_past_payload(dates, actual, predicted) -> list[dict]:
    """Pair test dates with actual and predicted closes."""
    rows = []
    for date, truth, pred in zip(dates, actual, predicted):
        label = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)
        rows.append(
            {
                "date": label,
                "actual": round(float(truth), 2),
                "predicted": round(float(pred), 2),
            }
        )
    return rows


def round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Round metric values for JSON and dashboard payloads."""
    rounded = {}
    for key, value in metrics.items():
        digits = 4 if key in {"r2", "skill_vs_persistence", "skill_vs_drift"} else 2
        rounded[key] = round(float(value), digits)
    return rounded


def write_metrics_files(output_dir: Path, ticker: str, payload: dict) -> Path:
    """Write per-ticker metrics and refresh the latest-run metrics.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ticker_path = output_dir / f"{ticker}_metrics.json"
    text = json.dumps(payload, indent=2) + "\n"
    ticker_path.write_text(text, encoding="utf-8")
    (output_dir / "metrics.json").write_text(text, encoding="utf-8")
    return ticker_path


def evaluate_and_plot(
    y_true,
    y_pred,
    prev_close,
    train_close,
    ticker: str,
    output_dir: Path,
    history=None,
    show: bool = True,
    dates=None,
    period: str | None = None,
) -> dict[str, float]:
    """Print regression metrics and save the prediction chart."""
    metrics = compute_metrics(y_true, y_pred, prev_close, train_close)

    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    plt.subplots_adjust(wspace=0.2)

    x_axis = dates if dates is not None else np.arange(len(y_true))
    axs[0].plot(x_axis, y_true, label="Actual", color="#2BCBBA", alpha=0.8, linewidth=2)
    axs[0].plot(x_axis, y_pred, label="Predicted", color="#F7B731", linestyle="--", linewidth=2)
    axs[0].plot(
        x_axis,
        persistence_forecast(prev_close),
        label="Persistence",
        color="#8B8FA8",
        linestyle=":",
        linewidth=2,
    )
    axs[0].set_title(f"{ticker}: Price Reconstruction", fontweight="bold", fontsize=12)
    axs[0].set_xlabel("Date" if dates is not None else "Days")
    axs[0].set_ylabel("Price")
    axs[0].legend()
    if dates is not None:
        fig.autofmt_xdate()

    if history is not None:
        axs[1].plot(history.history["loss"], label="Train Loss", color="#FF6B6B", linewidth=2)
        if "val_loss" in history.history:
            axs[1].plot(history.history["val_loss"], label="Val Loss", color="#4D96FF", linewidth=2)
        axs[1].set_title("Model Convergence (Loss)", fontweight="bold", fontsize=12)
        axs[1].set_xlabel("Epochs")
        axs[1].set_ylabel("Loss Score")
        axs[1].legend()
    else:
        axs[1].axis("off")
        axs[1].set_title("No neural training curve for this champion", fontweight="bold", fontsize=12)

    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / f"{ticker}_prediction.png"
    fig.savefig(chart_path, dpi=140, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    logger.info("R2 Score: %.4f", metrics["r2"])
    logger.info("MAPE: %.2f%%", metrics["mape"])
    logger.info("Average price error: %.2f", metrics["mae"])
    logger.info("Directional Accuracy: %.2f%%", metrics["directional_accuracy"])
    logger.info("Persistence MAE: %.2f", metrics["persistence_mae"])
    logger.info("Drift MAE: %.2f", metrics["drift_mae"])
    logger.info("Skill vs persistence: %.4f", metrics["skill_vs_persistence"])
    logger.info("Saved chart: %s", chart_path)
    payload = {"ticker": ticker, **round_metrics(metrics)}
    if period:
        payload["period"] = period
    metrics_path = write_metrics_files(output_dir, ticker, payload)
    logger.info("Saved metrics: %s", metrics_path)
    return metrics
