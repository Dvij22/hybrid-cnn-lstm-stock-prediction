"""Metric checks that do not need a trained network."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import (
    compute_metrics,
    directional_accuracy,
    drift_forecast,
    persistence_forecast,
    skill_score,
)


def test_directional_accuracy_compares_moves_against_previous_close():
    prev_close = np.array([100.0, 101.0, 99.0, 102.0])
    y_true = np.array([101.0, 100.0, 100.0, 101.0])
    y_pred = np.array([102.0, 100.5, 98.0, 103.0])
    # actual moves: up, down, up, down
    # predicted moves: up, down, down, up
    assert directional_accuracy(y_true, y_pred, prev_close) == 50.0


def test_directional_accuracy_treats_flat_closes_as_their_own_class():
    prev_close = np.array([100.0, 100.0, 100.0, 100.0])
    y_true = np.array([100.0, 100.0, 101.0, 99.0])
    matching_flat = np.array([100.0, 100.0, 101.0, 99.0])
    missed_flat = np.array([101.0, 99.0, 100.0, 100.0])
    assert directional_accuracy(y_true, matching_flat, prev_close) == 100.0
    assert directional_accuracy(y_true, missed_flat, prev_close) == 0.0


def test_persistence_and_drift_baselines_use_previous_close():
    prev_close = np.array([10.0, 11.0, 12.0])
    train_close = np.array([8.0, 9.0, 11.0])
    assert np.allclose(persistence_forecast(prev_close), prev_close)
    assert np.allclose(drift_forecast(prev_close, train_close), prev_close + 1.5)


def test_compute_metrics_reports_skill_against_persistence():
    prev_close = np.array([100.0, 100.0, 100.0, 100.0])
    y_true = np.array([101.0, 102.0, 103.0, 104.0])
    y_pred = np.array([101.0, 102.0, 103.0, 104.0])
    train_close = np.array([97.0, 98.0, 99.0, 100.0])
    metrics = compute_metrics(y_true, y_pred, prev_close, train_close)

    assert metrics["mae"] == 0.0
    assert metrics["persistence_mae"] > 0
    assert metrics["skill_vs_persistence"] == 1.0
    assert metrics["directional_accuracy"] == 100.0
    assert skill_score(2.0, 4.0) == 0.5
