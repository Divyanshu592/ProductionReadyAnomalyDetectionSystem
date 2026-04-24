"""Train, persist, and run inference for LSTM/GRU autoencoders."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras

from models.autoencoder import build_gru_autoencoder, build_lstm_autoencoder, set_global_seeds
from utils.config import (
    ARTIFACTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LATENT_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_WINDOW_SIZE,
)
from utils.logging_config import get_logger
from utils.thresholds import compute_reconstruction_errors

logger = get_logger(__name__)

ModelKind = Literal["lstm", "gru"]


@dataclass
class AnomalyModelBundle:
    """On-disk artifact bundle for API and dashboard."""

    window_size: int
    model_kind: ModelKind
    model_path: Path
    scaler_path: Path
    meta_path: Path

    @staticmethod
    def paths_for(kind: ModelKind, artifacts_dir: Path = ARTIFACTS_DIR) -> "AnomalyModelBundle":
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        suffix = "lstm" if kind == "lstm" else "gru"
        return AnomalyModelBundle(
            window_size=DEFAULT_WINDOW_SIZE,
            model_kind=kind,
            model_path=artifacts_dir / f"{suffix}_autoencoder.keras",
            scaler_path=artifacts_dir / f"{suffix}_scaler.pkl",
            meta_path=artifacts_dir / f"{suffix}_meta.json",
        )

    def save_meta(self, meta: dict[str, Any]) -> None:
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_meta(self) -> dict[str, Any]:
        if not self.meta_path.is_file():
            return {}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))


def train_autoencoder(
    kind: ModelKind,
    train_X: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    latent_dim: int = DEFAULT_LATENT_DIM,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    validation_split: float = 0.1,
    seed: int = 42,
) -> tuple[keras.Model, keras.callbacks.History]:
    if train_X.ndim != 3 or train_X.shape[1] != window_size or train_X.shape[2] != 1:
        raise ValueError(f"train_X expected (N, {window_size}, 1), got {train_X.shape}")

    set_global_seeds(seed)
    if kind == "lstm":
        model = build_lstm_autoencoder(window_size, latent_dim, learning_rate)
    else:
        model = build_gru_autoencoder(window_size, latent_dim, learning_rate)

    early = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
    )
    reduce = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
    )

    logger.info("Training %s autoencoder: samples=%d epochs=%d", kind, len(train_X), epochs)
    history = model.fit(
        train_X,
        train_X,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        shuffle=True,
        callbacks=[early, reduce],
        verbose=1,
    )
    return model, history


def save_bundle(
    model: keras.Model,
    scaler: MinMaxScaler,
    kind: ModelKind,
    window_size: int,
    extra_meta: Optional[dict[str, Any]] = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> AnomalyModelBundle:
    bundle = AnomalyModelBundle.paths_for(kind, artifacts_dir)
    model.save(bundle.model_path)
    joblib.dump(scaler, bundle.scaler_path)
    meta: dict[str, Any] = {
        "model_kind": kind,
        "window_size": window_size,
        "feature": "value",
    }
    if extra_meta:
        meta.update(extra_meta)
    bundle.window_size = window_size
    bundle.save_meta(meta)
    logger.info("Saved bundle for %s to %s", kind, artifacts_dir)
    return bundle


def load_model_only(kind: ModelKind, artifacts_dir: Path = ARTIFACTS_DIR) -> keras.Model:
    bundle = AnomalyModelBundle.paths_for(kind, artifacts_dir)
    if not bundle.model_path.is_file():
        raise FileNotFoundError(f"Missing model file: {bundle.model_path}")
    return keras.models.load_model(bundle.model_path)


def load_scaler(kind: ModelKind, artifacts_dir: Path = ARTIFACTS_DIR) -> MinMaxScaler:
    bundle = AnomalyModelBundle.paths_for(kind, artifacts_dir)
    if not bundle.scaler_path.is_file():
        raise FileNotFoundError(f"Missing scaler file: {bundle.scaler_path}")
    return joblib.load(bundle.scaler_path)


def load_bundle(kind: ModelKind, artifacts_dir: Path = ARTIFACTS_DIR) -> tuple[keras.Model, MinMaxScaler, dict[str, Any]]:
    model = load_model_only(kind, artifacts_dir)
    scaler = load_scaler(kind, artifacts_dir)
    meta = AnomalyModelBundle.paths_for(kind, artifacts_dir).load_meta()
    return model, scaler, meta


def predict_reconstruction(model: keras.Model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and per-sample MSE reconstruction error."""
    y_pred = model.predict(X, verbose=0)
    err = compute_reconstruction_errors(X, y_pred)
    return y_pred, err
