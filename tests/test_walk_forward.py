"""Walk-forward fold and baseline checks that stay offline and skip TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import SPLIT_EMBARGO, WINDOW_SIZE
from src.baselines import (
    frame_before_holdout,
    holdout_test_start,
    run_sklearn_walk_forward,
    select_champion,
    walk_forward_folds,
)
from src.preprocess import preprocess_data, split_sample_bounds


def _sample_frame(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0.02, 1.0, n))
    log_return = np.zeros(n)
    log_return[1:] = np.log(close[1:] / close[:-1])
    return pd.DataFrame(
        {
            "Close": close,
            "Log_Return": log_return,
            "Lag_Return_1": np.roll(log_return, 1),
            "Lag_Return_2": np.roll(log_return, 2),
            "Lag_Return_3": np.roll(log_return, 3),
            "Realized_Vol_10": pd.Series(log_return).rolling(10).std().fillna(0.01).to_numpy(),
            "RSI_14": rng.uniform(20, 80, n),
            "Volume_Z_20": rng.normal(0, 1, n),
        }
    )


def test_walk_forward_folds_are_expanding_and_embargoed():
    folds = walk_forward_folds(200, n_folds=3, test_size=40, embargo=SPLIT_EMBARGO)
    assert len(folds) == 3
    previous_train_end = -1
    for fold in folds:
        assert fold.train_idx[0] == 0
        assert fold.train_idx[-1] + SPLIT_EMBARGO < fold.test_idx[0]
        assert set(fold.train_idx).isdisjoint(set(fold.test_idx))
        assert fold.train_idx[-1] > previous_train_end
        previous_train_end = fold.train_idx[-1]
        assert len(fold.test_idx) == 40
    assert folds[-1].test_idx[-1] == 199


def test_walk_forward_folds_never_touch_the_holdout_test_block():
    df = _sample_frame(800)
    split = preprocess_data(df)
    n_samples = len(df) - WINDOW_SIZE
    _, _, test_slice = split_sample_bounds(n_samples)
    pre_holdout = frame_before_holdout(df)
    wf_samples = len(pre_holdout) - WINDOW_SIZE
    folds = walk_forward_folds(wf_samples, n_folds=3, test_size=40, embargo=SPLIT_EMBARGO)

    assert holdout_test_start(n_samples) == test_slice.start
    assert wf_samples == test_slice.start
    assert pre_holdout.index[-1] < df.index[int(split.test_target_idx[0])]
    for fold in folds:
        assert fold.train_idx[-1] < test_slice.start
        assert fold.test_idx[-1] < test_slice.start
        assert set(fold.test_idx).isdisjoint(set(range(test_slice.start, n_samples)))
    assert int(split.test_target_idx[0]) not in set(range(WINDOW_SIZE, WINDOW_SIZE + wf_samples))


def test_sklearn_walk_forward_scores_baselines_without_tensorflow():
    results = run_sklearn_walk_forward(_sample_frame(), n_folds=2, test_size=30)
    assert set(results) == {"persistence", "drift", "ridge", "gbdt"}
    for metrics in results.values():
        assert "mae" in metrics
        assert "skill_vs_persistence" in metrics
        assert np.isfinite(metrics["mae"])


def test_champion_stays_with_persistence_when_learned_models_do_not_beat_it():
    walk_forward = {
        "persistence": {"mae": 1.0, "skill_vs_persistence": 0.0},
        "drift": {"mae": 1.2, "skill_vs_persistence": -0.2},
        "ridge": {"mae": 1.1, "skill_vs_persistence": -0.1},
        "gbdt": {"mae": 1.3, "skill_vs_persistence": -0.3},
        "cnn_lstm": {"mae": 1.05, "skill_vs_persistence": -0.05},
    }
    assert select_champion(walk_forward) == "persistence"


def test_champion_promotes_a_learned_model_only_when_it_beats_persistence():
    walk_forward = {
        "persistence": {"mae": 1.0, "skill_vs_persistence": 0.0},
        "drift": {"mae": 0.95, "skill_vs_persistence": 0.05},
        "ridge": {"mae": 0.80, "skill_vs_persistence": 0.20},
        "gbdt": {"mae": 0.85, "skill_vs_persistence": 0.15},
        "cnn_lstm": {"mae": 0.90, "skill_vs_persistence": 0.10},
    }
    assert select_champion(walk_forward) == "ridge"
