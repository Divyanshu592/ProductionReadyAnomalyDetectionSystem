"""Business logic for scoring time-series with persisted autoencoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data.data_loader import build_sequences
from models.training import load_bundle, predict_reconstruction
from utils.thresholds import apply_thresholds
from utils.logging_config import get_logger

logger = get_logger(__name__)


def predict_anomalies_from_values(
    values: list[float],
    model_kind: str,
    k_sigma: float,
    percentile: float,
    use_statistical: bool,
    use_percentile: bool,
    artifacts_dir: Path,
) -> dict:
    kind = "lstm" if model_kind == "lstm" else "gru"
    model, scaler, meta = load_bundle(kind, artifacts_dir)
    window_size = int(meta.get("window_size", model.input_shape[1]))

    arr = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    scaled = scaler.transform(arr).flatten()
    X = build_sequences(scaled, window_size)
    if len(X) == 0:
        raise ValueError(
            f"Need at least {window_size} points for window_size={window_size}; got {len(values)}"
        )

    _, errors = predict_reconstruction(model, X)
    labels, thr_meta = apply_thresholds(
        errors,
        k_sigma=k_sigma,
        percentile=percentile,
        use_statistical=use_statistical,
        use_percentile=use_percentile,
    )

    end_indices = [window_size - 1 + i for i in range(len(errors))]

    return {
        "anomaly_scores": errors.astype(float).tolist(),
        "anomaly_labels": labels.astype(int).tolist(),
        "window_size": window_size,
        "timestep_end_indices": end_indices,
        "thresholds": thr_meta,
        "model": kind,
    }
