"""Save and load a ticker's champion model, scaler, and metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np

from config import MODEL_DIR
from src.features import feature_hash

SKLEARN_CHAMPIONS = {"ridge", "gbdt"}
BASELINE_CHAMPIONS = {"persistence", "drift"}
TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-^=]{1,20}$")


def validate_ticker(raw: str) -> str:
    """Normalize a Yahoo ticker and reject values that are unsafe as path segments."""
    ticker = str(raw).strip().upper()
    if ".." in ticker or not TICKER_PATTERN.match(ticker):
        raise ValueError("Enter a Yahoo Finance ticker such as AAPL or RELIANCE.NS.")
    return ticker


def ticker_dir(ticker: str, model_dir: str | Path = MODEL_DIR) -> Path:
    return Path(model_dir) / validate_ticker(ticker)


def metadata_path(ticker: str, model_dir: str | Path = MODEL_DIR) -> Path:
    return ticker_dir(ticker, model_dir) / "metadata.json"


def has_cached_model(ticker: str, model_dir: str | Path = MODEL_DIR) -> bool:
    return metadata_path(ticker, model_dir).is_file()


def save_registry(
    ticker: str,
    metadata: dict,
    scaler,
    residuals,
    model=None,
    model_dir: str | Path = MODEL_DIR,
) -> Path:
    """Write champion artifacts under models/{TICKER}/."""
    folder = ticker_dir(ticker, model_dir)
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload.setdefault("feature_hash", feature_hash())
    (folder / "metadata.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    joblib.dump(scaler, folder / "scaler.joblib")
    np.save(folder / "residuals.npy", np.asarray(residuals, dtype=float))

    champion = payload.get("champion", "persistence")
    keras_path = folder / "model.keras"
    sklearn_path = folder / "model.joblib"
    if keras_path.exists():
        keras_path.unlink()
    if sklearn_path.exists():
        sklearn_path.unlink()

    if champion in SKLEARN_CHAMPIONS:
        if model is None:
            raise ValueError(f"Champion {champion} needs a fitted sklearn model.")
        joblib.dump(model, sklearn_path)
    elif champion == "cnn_lstm":
        if model is None:
            raise ValueError("Champion cnn_lstm needs a fitted Keras model.")
        model.save(keras_path)
    return folder


def load_registry(ticker: str, model_dir: str | Path = MODEL_DIR) -> dict:
    """Load cached champion artifacts. Raises FileNotFoundError when missing."""
    folder = ticker_dir(ticker, model_dir)
    meta_file = folder / "metadata.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"No cached model for {validate_ticker(ticker)}. Train first.")

    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    expected = feature_hash(metadata.get("feature_cols"), metadata.get("window_size"))
    if metadata.get("feature_hash") != expected:
        raise ValueError(
            f"Cached model for {validate_ticker(ticker)} does not match the current feature contract. Retrain first."
        )

    scaler = joblib.load(folder / "scaler.joblib")
    residuals = np.load(folder / "residuals.npy")
    champion = metadata.get("champion", "persistence")
    model = None
    if champion in SKLEARN_CHAMPIONS:
        model = joblib.load(folder / "model.joblib")
    elif champion == "cnn_lstm":
        from tensorflow.keras.models import load_model

        model = load_model(folder / "model.keras")
    return {
        "metadata": metadata,
        "scaler": scaler,
        "residuals": residuals,
        "model": model,
        "champion": champion,
        "folder": folder,
    }
