"""Score the trained model and plot actual vs predicted prices."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

from src.preprocess import invert_close


def score_predictions(model, X_test, y_test, scaler, feature_cols, target_idx) -> dict:
    """Return dollar predictions, actuals, and headline metrics."""
    y_pred = invert_close(model.predict(X_test, verbose=0), scaler, feature_cols, target_idx)
    y_true = invert_close(y_test, scaler, feature_cols, target_idx)

    residuals = y_true - y_pred
    actual_move = np.diff(y_true) > 0
    pred_move = np.diff(y_pred) > 0
    metrics = {
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs(residuals / y_true)) * 100),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "directional_accuracy": float(np.mean(actual_move == pred_move) * 100),
    }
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


def evaluate_and_plot(
    model,
    history,
    X_test,
    y_test,
    scaler,
    feature_cols,
    target_idx,
    ticker: str,
    output_dir: Path,
    show: bool = True,
    dates=None,
    period: str | None = None,
) -> dict[str, float]:
    """Print regression metrics and save the prediction chart."""
    scored = score_predictions(model, X_test, y_test, scaler, feature_cols, target_idx)
    y_true = scored["actual"]
    y_pred = scored["predicted"]
    metrics = scored["metrics"]

    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    plt.subplots_adjust(wspace=0.2)

    x_axis = dates if dates is not None else np.arange(len(y_true))
    axs[0].plot(x_axis, y_true, label="Actual", color="#2BCBBA", alpha=0.8, linewidth=2)
    axs[0].plot(x_axis, y_pred, label="Predicted", color="#F7B731", linestyle="--", linewidth=2)
    axs[0].set_title(f"{ticker}: Price Prediction", fontweight="bold", fontsize=12)
    axs[0].set_xlabel("Date" if dates is not None else "Days")
    axs[0].set_ylabel("Price ($)")
    axs[0].legend()
    if dates is not None:
        fig.autofmt_xdate()

    axs[1].plot(history.history["loss"], label="Train Loss", color="#FF6B6B", linewidth=2)
    axs[1].plot(history.history["val_loss"], label="Val Loss", color="#4D96FF", linewidth=2)
    axs[1].set_title("Model Convergence (Loss)", fontweight="bold", fontsize=12)
    axs[1].set_xlabel("Epochs")
    axs[1].set_ylabel("Loss Score")
    axs[1].legend()

    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / f"{ticker}_prediction.png"
    fig.savefig(chart_path, dpi=140, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print(f"R2 Score: {metrics['r2']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"Average dollar error: ${metrics['mae']:.2f}")
    print(f"Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
    print(f"Saved chart: {chart_path}")
    payload = {
        "ticker": ticker,
        "r2": round(metrics["r2"], 4),
        "mape": round(metrics["mape"], 2),
        "mae": round(metrics["mae"], 2),
        "directional_accuracy": round(metrics["directional_accuracy"], 2),
    }
    if period:
        payload["period"] = period
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return metrics
