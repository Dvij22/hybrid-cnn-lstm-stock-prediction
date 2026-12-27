"""Hybrid CNN-LSTM model used for next-day return prediction."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Conv1D, Dense, Dropout, Input
from tensorflow.keras.models import Model

from config import (
    BATCH_SIZE,
    CONV_FILTERS,
    CONV_KERNEL_SIZE,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    FEATURE_COLS,
    LEARNING_RATE,
    LSTM_UNITS,
    SPLIT_EMBARGO,
    TARGET_COL,
    WALK_FORWARD_CNN_EPOCHS,
    WALK_FORWARD_FOLDS,
    WALK_FORWARD_TEST_SIZE,
    WINDOW_SIZE,
)
from src.baselines import scale_fold, score_return_forecast, walk_forward_folds
from src.preprocess import make_windows


def build_cnn_lstm(input_shape: tuple[int, int]) -> Model:
    """Conv1D for local patterns, then two LSTM layers for sequence memory."""
    inputs = Input(shape=input_shape)
    x = Conv1D(filters=CONV_FILTERS, kernel_size=CONV_KERNEL_SIZE, activation="relu")(inputs)
    x = LSTM(units=LSTM_UNITS, return_sequences=True)(x)
    x = Dropout(DROPOUT_RATE)(x)
    x = LSTM(units=LSTM_UNITS, return_sequences=False)(x)
    outputs = Dense(1)(x)

    model = Model(inputs=inputs, outputs=outputs, name="cnn_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.Huber(),
    )
    return model


def fit_cnn_lstm(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    epochs: int = EPOCHS,
    verbose: int = 0,
    callbacks=None,
):
    """Train a CNN-LSTM on windowed return features."""
    model = build_cnn_lstm((X_train.shape[1], X_train.shape[2]))
    fit_callbacks = list(callbacks or [])
    validation_data = None
    if X_val is not None and y_val is not None and len(X_val):
        validation_data = (X_val, y_val)
        if not any(isinstance(cb, EarlyStopping) for cb in fit_callbacks):
            fit_callbacks.append(
                EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)
            )
    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=verbose,
        callbacks=fit_callbacks,
    )
    return model, history


def predict_cnn_returns(model, windows: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(windows, verbose=0), dtype=float).reshape(-1)


def run_cnn_walk_forward(
    df,
    n_folds: int = WALK_FORWARD_FOLDS,
    test_size: int = WALK_FORWARD_TEST_SIZE,
    window_size: int = WINDOW_SIZE,
    embargo: int = SPLIT_EMBARGO,
    epochs: int = WALK_FORWARD_CNN_EPOCHS,
) -> dict[str, float]:
    """Walk-forward CNN-LSTM with a reduced epoch budget."""
    features = df[list(FEATURE_COLS)]
    target = df[TARGET_COL].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    dummy = np.zeros(len(df))
    _, _, target_rows = make_windows(dummy, target, window_size)
    folds = walk_forward_folds(len(target_rows), n_folds=n_folds, test_size=test_size, embargo=embargo)

    fold_metrics = []
    for fold in folds:
        train_rows = target_rows[fold.train_idx]
        test_rows = target_rows[fold.test_idx]
        _, scaled = scale_fold(features, train_rows)
        X, y, _ = make_windows(scaled, target, window_size)
        model, _ = fit_cnn_lstm(X[fold.train_idx], y[fold.train_idx], epochs=epochs, verbose=0)
        y_pred = predict_cnn_returns(model, X[fold.test_idx])
        prev_close = close[test_rows - 1]
        train_close = close[: int(train_rows[-1]) + 1]
        fold_metrics.append(score_return_forecast(y[fold.test_idx], y_pred, prev_close, train_close))
        keras.backend.clear_session()

    keys = fold_metrics[0].keys()
    return {key: float(np.mean([row[key] for row in fold_metrics])) for key in keys}
