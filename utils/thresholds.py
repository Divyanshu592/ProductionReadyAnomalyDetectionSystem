"""Reconstruction-error thresholding: statistical and percentile-based."""

from __future__ import annotations

import numpy as np


def compute_reconstruction_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-sample mean squared reconstruction error."""
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return np.mean(np.square(y_true - y_pred), axis=tuple(range(1, y_true.ndim)))


def statistical_threshold(errors: np.ndarray, k: float = 3.0) -> float:
    """Threshold = mean(errors) + k * std(errors)."""
    if errors.size == 0:
        raise ValueError("errors array is empty")
    mu = float(np.mean(errors))
    sigma = float(np.std(errors))
    return mu + k * sigma


def percentile_threshold(errors: np.ndarray, percentile: float = 99.0) -> float:
    """Threshold at given percentile of training (or calibration) errors."""
    if errors.size == 0:
        raise ValueError("errors array is empty")
    p = float(np.clip(percentile, 0.0, 100.0))
    return float(np.percentile(errors, p))


def apply_thresholds(
    errors: np.ndarray,
    k_sigma: float,
    percentile: float,
    use_statistical: bool = True,
    use_percentile: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Combine thresholds: anomaly if error exceeds EITHER active threshold (OR logic).
    Thresholds are derived from the same ``errors`` array (calibration == evaluation set).
    Returns binary labels and threshold metadata.
    """
    meta: dict[str, float] = {}
    masks = []

    if use_statistical:
        t_stat = statistical_threshold(errors, k=k_sigma)
        meta["threshold_statistical"] = t_stat
        masks.append(errors > t_stat)

    if use_percentile:
        t_pct = percentile_threshold(errors, percentile=percentile)
        meta["threshold_percentile"] = t_pct
        masks.append(errors > t_pct)

    if not masks:
        raise ValueError("At least one of use_statistical or use_percentile must be True")

    combined = masks[0]
    for m in masks[1:]:
        combined = combined | m

    meta["k_sigma"] = float(k_sigma)
    meta["percentile"] = float(percentile)
    return combined.astype(np.int32), meta


def calibrate_on_train_apply_to_series(
    train_errors: np.ndarray,
    series_errors: np.ndarray,
    k_sigma: float,
    percentile: float,
    use_statistical: bool = True,
    use_percentile: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Fit thresholds on training reconstruction errors only, then label ``series_errors``.
    This matches typical production calibration (no peeking at test).
    """
    meta: dict[str, float] = {"k_sigma": float(k_sigma), "percentile": float(percentile)}
    masks = []

    if use_statistical:
        t_stat = statistical_threshold(train_errors, k=k_sigma)
        meta["threshold_statistical"] = t_stat
        masks.append(series_errors > t_stat)

    if use_percentile:
        t_pct = percentile_threshold(train_errors, percentile=percentile)
        meta["threshold_percentile"] = t_pct
        masks.append(series_errors > t_pct)

    if not masks:
        raise ValueError("At least one of use_statistical or use_percentile must be True")

    combined = masks[0]
    for m in masks[1:]:
        combined = combined | m
    return combined.astype(np.int32), meta
