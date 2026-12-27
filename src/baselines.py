"""Simple return baselines, sklearn models, and walk-forward fold helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler

from config import (
    FEATURE_COLS,
    SPLIT_EMBARGO,
    TARGET_COL,
    WALK_FORWARD_FOLDS,
    WALK_FORWARD_TEST_SIZE,
    WINDOW_SIZE,
)
from src.evaluate import compute_metrics, skill_score
from src.features import reconstruct_closes
from src.preprocess import make_windows, split_sample_bounds

LEARNED_MODELS = ("ridge", "gbdt", "cnn_lstm")
SIMPLE_MODELS = ("persistence", "drift")
CHAMPION_ORDER = ("persistence", "drift", "ridge", "gbdt", "cnn_lstm")


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding-origin fold with an embargo before the test block."""

    train_idx: np.ndarray
    test_idx: np.ndarray


def flatten_windows(windows: np.ndarray) -> np.ndarray:
    """Collapse (n, window, features) samples into a 2-D sklearn matrix."""
    values = np.asarray(windows)
    return values.reshape(len(values), -1)


def persistence_returns(n: int) -> np.ndarray:
    """Tomorrow's close equals today's close, so the log return is zero."""
    return np.zeros(int(n), dtype=float)


def drift_returns(train_returns, n: int) -> np.ndarray:
    """Constant next-day log return equal to the training-period mean."""
    history = np.asarray(train_returns, dtype=float)
    step = float(np.mean(history)) if len(history) else 0.0
    return np.full(int(n), step, dtype=float)


def fit_ridge(X_train: np.ndarray, y_train: np.ndarray) -> Ridge:
    model = Ridge(alpha=1.0)
    model.fit(flatten_windows(X_train), np.asarray(y_train, dtype=float))
    return model


def fit_gbdt(X_train: np.ndarray, y_train: np.ndarray) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.08, random_state=42)
    model.fit(flatten_windows(X_train), np.asarray(y_train, dtype=float))
    return model


def predict_sklearn_returns(model, windows: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(flatten_windows(windows)), dtype=float).reshape(-1)


def holdout_test_start(n_samples: int) -> int:
    """Return the first holdout-test sample index for the embargoed 70/15/15 split."""
    _, _, test_slice = split_sample_bounds(n_samples)
    return int(test_slice.start)


def frame_before_holdout(df, window_size: int = WINDOW_SIZE):
    """Drop rows at or after the first holdout test target so walk-forward cannot see that block."""
    n_samples = len(df) - window_size
    test_start = holdout_test_start(n_samples)
    first_test_row = window_size + test_start
    if first_test_row <= window_size:
        raise ValueError("Holdout test cut leaves no pre-test history for walk-forward.")
    return df.iloc[:first_test_row].copy()


def walk_forward_folds(
    n_samples: int,
    n_folds: int = WALK_FORWARD_FOLDS,
    test_size: int = WALK_FORWARD_TEST_SIZE,
    embargo: int = SPLIT_EMBARGO,
) -> list[WalkForwardFold]:
    """Build expanding walk-forward folds that keep an embargo before each test block."""
    if n_folds < 1 or test_size < 1:
        raise ValueError("Walk-forward needs at least one fold and one test sample.")
    needed = n_folds * test_size + embargo + 1
    if n_samples < needed:
        raise ValueError(
            f"Not enough window samples ({n_samples}) for {n_folds} walk-forward folds of "
            f"{test_size} with embargo {embargo}."
        )

    folds: list[WalkForwardFold] = []
    for fold in range(n_folds):
        test_end = n_samples - (n_folds - 1 - fold) * test_size
        test_start = test_end - test_size
        train_end = test_start - embargo
        if train_end < 1 or test_start < 1:
            raise ValueError("Walk-forward fold is empty after applying the embargo.")
        folds.append(
            WalkForwardFold(
                train_idx=np.arange(0, train_end),
                test_idx=np.arange(test_start, test_end),
            )
        )
    return folds


def scale_fold(features, train_target_rows: np.ndarray) -> tuple[MinMaxScaler, np.ndarray]:
    """Fit a MinMax scaler on the fold's training period only."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_end_row = int(train_target_rows[-1])
    scaler.fit(features.iloc[: train_end_row + 1])
    return scaler, scaler.transform(features)


def score_return_forecast(y_true_ret, y_pred_ret, prev_close, train_close) -> dict[str, float]:
    """Score reconstructed prices from predicted log returns."""
    actual = reconstruct_closes(prev_close, y_true_ret)
    predicted = reconstruct_closes(prev_close, y_pred_ret)
    return compute_metrics(actual, predicted, prev_close, train_close)


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def run_sklearn_walk_forward(
    df,
    n_folds: int = WALK_FORWARD_FOLDS,
    test_size: int = WALK_FORWARD_TEST_SIZE,
    window_size: int = WINDOW_SIZE,
    embargo: int = SPLIT_EMBARGO,
) -> dict[str, dict[str, float]]:
    """Walk-forward persistence, drift, Ridge, and GBDT without TensorFlow."""
    feature_cols = list(FEATURE_COLS)
    features = df[feature_cols]
    target = df[TARGET_COL].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    dummy = np.zeros(len(df))
    _, _, target_rows = make_windows(dummy, target, window_size)
    folds = walk_forward_folds(len(target_rows), n_folds=n_folds, test_size=test_size, embargo=embargo)

    scores: dict[str, list[dict[str, float]]] = {name: [] for name in (*SIMPLE_MODELS, "ridge", "gbdt")}
    for fold in folds:
        train_rows = target_rows[fold.train_idx]
        test_rows = target_rows[fold.test_idx]
        _, scaled = scale_fold(features, train_rows)
        X, y, _ = make_windows(scaled, target, window_size)
        X_train, y_train = X[fold.train_idx], y[fold.train_idx]
        X_test, y_test = X[fold.test_idx], y[fold.test_idx]
        prev_close = close[test_rows - 1]
        train_close = close[: int(train_rows[-1]) + 1]

        predictions = {
            "persistence": persistence_returns(len(y_test)),
            "drift": drift_returns(y_train, len(y_test)),
            "ridge": predict_sklearn_returns(fit_ridge(X_train, y_train), X_test),
            "gbdt": predict_sklearn_returns(fit_gbdt(X_train, y_train), X_test),
        }
        for name, y_pred in predictions.items():
            scores[name].append(score_return_forecast(y_test, y_pred, prev_close, train_close))

    return {name: _mean_metrics(rows) for name, rows in scores.items()}


def select_champion(walk_forward: dict[str, dict[str, float]]) -> str:
    """Pick the lowest walk-forward MAE. Ties keep the simpler model."""
    if not walk_forward:
        return "persistence"
    best_name = "persistence"
    best_mae = float(walk_forward.get("persistence", {}).get("mae", np.inf))
    for name in CHAMPION_ORDER[1:]:
        metrics = walk_forward.get(name)
        if not metrics:
            continue
        mae = float(metrics["mae"])
        if mae < best_mae - 1e-12:
            best_name = name
            best_mae = mae
    persistence_mae = float(walk_forward.get("persistence", {}).get("mae", best_mae))
    if best_name in LEARNED_MODELS:
        skill = skill_score(best_mae, persistence_mae)
        if skill <= 0:
            return "persistence"
    return best_name
