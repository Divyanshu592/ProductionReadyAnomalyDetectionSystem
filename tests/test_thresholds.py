import numpy as np

from utils.thresholds import (
    apply_thresholds,
    calibrate_on_train_apply_to_series,
    compute_reconstruction_errors,
    percentile_threshold,
    statistical_threshold,
)


def test_reconstruction_errors_shape():
    y = np.random.randn(10, 5, 1).astype(np.float32)
    p = y + 0.1
    e = compute_reconstruction_errors(y, p)
    assert e.shape == (10,)


def test_statistical_and_percentile():
    rng = np.random.default_rng(0)
    err = rng.normal(1.0, 0.1, size=500).astype(np.float64)
    t1 = statistical_threshold(err, k=3.0)
    t2 = percentile_threshold(err, 99.0)
    assert t1 > np.mean(err)
    assert t2 >= np.percentile(err, 98.0)


def test_apply_thresholds_or_logic():
    err = np.array([0.0, 0.5, 2.0, 5.0], dtype=np.float64)
    labels, meta = apply_thresholds(err, k_sigma=1.0, percentile=99.0, use_statistical=True, use_percentile=True)
    assert labels.dtype == np.int32
    assert "threshold_statistical" in meta


def test_calibrate_train_apply_series():
    rng = np.random.default_rng(1)
    train_err = rng.normal(0.5, 0.05, size=200)
    series_err = rng.normal(0.5, 0.2, size=300)
    labels, meta = calibrate_on_train_apply_to_series(
        train_err,
        series_err,
        k_sigma=4.0,
        percentile=99.0,
        use_statistical=True,
        use_percentile=True,
    )
    assert len(labels) == len(series_err)
    assert 0 <= int(labels.sum()) <= len(series_err)
