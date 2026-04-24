import numpy as np
import pandas as pd

from data.data_loader import build_sequences, preprocess_series


def test_build_sequences():
    s = np.linspace(0, 1, 25, dtype=np.float32)
    X = build_sequences(s, window_size=10)
    assert X.shape == (16, 10, 1)


def test_preprocess_series_basic():
    df = pd.DataFrame({"value": np.sin(np.linspace(0, 20, 400)) + 1.0})
    train_X, _test_X, full_X, scaler, frame, split_idx = preprocess_series(df, window_size=30, train_split=0.8)
    assert train_X.ndim == 3
    assert full_X.ndim == 3
    assert len(frame) == 400
    assert scaler.data_min_ is not None
    assert 0 < split_idx < len(frame)
