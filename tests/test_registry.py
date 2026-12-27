"""Registry round-trips that do not train TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import feature_hash
import pytest

from src.registry import load_registry, save_registry, ticker_dir, validate_ticker


def test_registry_saves_sklearn_champion_metadata_and_scaler(tmp_path):
    scaler = MinMaxScaler()
    scaler.fit(np.array([[0.0, 1.0], [1.0, 2.0]]))
    model = Ridge().fit(np.array([[0.0], [1.0], [2.0]]), np.array([0.0, 0.1, 0.2]))
    save_registry(
        "AAPL",
        {
            "ticker": "AAPL",
            "champion": "ridge",
            "seed": 42,
            "data_cutoff": "2026-12-24",
            "feature_hash": feature_hash(),
            "feature_cols": None,
            "window_size": 30,
            "drift_mean": 0.0012,
        },
        scaler,
        residuals=np.array([0.01, -0.02]),
        model=model,
        model_dir=tmp_path,
    )
    loaded = load_registry("AAPL", model_dir=tmp_path)
    assert loaded["champion"] == "ridge"
    assert loaded["metadata"]["data_cutoff"] == "2026-12-24"
    assert loaded["metadata"]["seed"] == 42
    assert loaded["metadata"]["drift_mean"] == 0.0012
    assert np.allclose(loaded["residuals"], [0.01, -0.02])
    assert np.isclose(loaded["model"].predict([[1.5]])[0], model.predict([[1.5]])[0])


def test_registry_rejects_unsafe_ticker_path_segments(tmp_path):
    with pytest.raises(ValueError, match="Yahoo Finance ticker"):
        validate_ticker("../secret")
    with pytest.raises(ValueError, match="Yahoo Finance ticker"):
        ticker_dir("..AAPL", model_dir=tmp_path)
