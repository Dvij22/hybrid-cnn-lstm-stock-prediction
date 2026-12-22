"""Hybrid CNN-LSTM model used for next-day close prediction."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import LSTM, Conv1D, Dense, Dropout, Input
from tensorflow.keras.models import Model

from config import (
    CONV_FILTERS,
    CONV_KERNEL_SIZE,
    DROPOUT_RATE,
    LEARNING_RATE,
    LSTM_UNITS,
)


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
