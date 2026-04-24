"""LSTM and GRU autoencoder architectures (symmetric encoder–decoder)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from utils.config import DEFAULT_LATENT_DIM, DEFAULT_LEARNING_RATE, DEFAULT_WINDOW_SIZE


def build_lstm_autoencoder(
    window_size: int = DEFAULT_WINDOW_SIZE,
    latent_dim: int = DEFAULT_LATENT_DIM,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Stacked LSTM autoencoder with TimeDistributed output reconstruction."""
    inp = layers.Input(shape=(window_size, 1), name="series_input")
    x = layers.LSTM(64, return_sequences=True, name="enc_lstm_1")(inp)
    x = layers.LSTM(32, return_sequences=False, name="enc_lstm_2")(x)
    x = layers.Dense(latent_dim, activation="relu", name="bottleneck")(x)
    x = layers.RepeatVector(window_size, name="repeat")(x)
    x = layers.LSTM(32, return_sequences=True, name="dec_lstm_1")(x)
    x = layers.LSTM(64, return_sequences=True, name="dec_lstm_2")(x)
    out = layers.TimeDistributed(layers.Dense(1), name="reconstruction")(x)

    model = keras.Model(inp, out, name="lstm_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_gru_autoencoder(
    window_size: int = DEFAULT_WINDOW_SIZE,
    latent_dim: int = DEFAULT_LATENT_DIM,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Same capacity pattern as LSTM version for fair comparison."""
    inp = layers.Input(shape=(window_size, 1), name="series_input")
    x = layers.GRU(64, return_sequences=True, name="enc_gru_1")(inp)
    x = layers.GRU(32, return_sequences=False, name="enc_gru_2")(x)
    x = layers.Dense(latent_dim, activation="relu", name="bottleneck")(x)
    x = layers.RepeatVector(window_size, name="repeat")(x)
    x = layers.GRU(32, return_sequences=True, name="dec_gru_1")(x)
    x = layers.GRU(64, return_sequences=True, name="dec_gru_2")(x)
    out = layers.TimeDistributed(layers.Dense(1), name="reconstruction")(x)

    model = keras.Model(inp, out, name="gru_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def set_global_seeds(seed: int = 42) -> None:
    tf.random.set_seed(seed)
