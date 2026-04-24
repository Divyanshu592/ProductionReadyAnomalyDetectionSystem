"""Load CSV or Yahoo Finance data; preprocess and build sliding windows."""

from __future__ import annotations

import io
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from utils.config import DEFAULT_PERIOD, DEFAULT_TICKER, DEFAULT_WINDOW_SIZE
from utils.logging_config import get_logger

logger = get_logger(__name__)


def fetch_yahoo_series(
    ticker: str = DEFAULT_TICKER,
    period: str = DEFAULT_PERIOD,
    feature_col: str = "Close",
) -> pd.DataFrame:
    """
    Download historical OHLCV from Yahoo Finance via yfinance.
    period: e.g. '2y', '5y', 'max'
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is required for default data. pip install yfinance") from exc

    logger.info("Fetching Yahoo Finance data: ticker=%s period=%s", ticker, period)
    df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for ticker={ticker!r} period={period!r}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    if feature_col not in df.columns:
        raise KeyError(f"Column {feature_col!r} not in dataframe columns: {list(df.columns)}")

    out = df[[feature_col]].copy()
    out.columns = ["value"]
    out = out.sort_index()
    return out


def load_user_csv(file_bytes: bytes, value_column: Optional[str] = None) -> pd.DataFrame:
    """Parse uploaded CSV; use first numeric column or specified column as series."""
    buf = io.BytesIO(file_bytes)
    df = pd.read_csv(buf)
    if df.empty:
        raise ValueError("Uploaded CSV is empty")

    if value_column and value_column in df.columns:
        series = df[value_column].astype(float)
    else:
        numeric = df.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            raise ValueError("No numeric column found in CSV; specify value_column.")
        series = numeric.iloc[:, 0].astype(float)

    # Optional datetime index
    date_cols = [c for c in df.columns if str(c).lower() in ("date", "timestamp", "time", "datetime")]
    if date_cols:
        idx = pd.to_datetime(df[date_cols[0]], errors="coerce")
        out = pd.DataFrame({"value": series.values}, index=idx)
    else:
        out = pd.DataFrame({"value": series.values})

    out = out.dropna()
    return out


def preprocess_series(
    df: pd.DataFrame,
    window_size: int = DEFAULT_WINDOW_SIZE,
    train_split: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, MinMaxScaler, pd.DataFrame, int]:
    """
    Handle missing values, MinMax normalize full series, split train/test indices.

    Returns:
        train_X: windows from training portion only (for fitting the autoencoder)
        test_X: windows whose last timestep lies in the test index range
        full_X: all sliding windows over the entire series (for inference / plots)
        scaler, frame (with value_norm), split_idx (first test row index in frame)
    """
    if "value" not in df.columns:
        raise KeyError("DataFrame must contain column 'value'")

    frame = df.copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"])

    # Forward/backward fill then drop remaining NaNs
    frame["value"] = frame["value"].ffill().bfill()
    frame = frame.dropna(subset=["value"])

    if len(frame) < window_size + 10:
        raise ValueError(
            f"Not enough rows ({len(frame)}) for window_size={window_size}. "
            "Use a longer period or smaller window."
        )

    values = frame["value"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaled = scaler.fit_transform(values).flatten()
    frame["value_norm"] = scaled

    n = len(frame)
    split_idx = int(n * train_split)
    split_idx = max(split_idx, window_size + 1)
    split_idx = min(split_idx, n - window_size - 1)

    full_scaled = frame["value_norm"].values
    full_X = build_sequences(full_scaled, window_size)

    train_scaled = frame["value_norm"].iloc[:split_idx].values
    train_X = build_sequences(train_scaled, window_size)

    # Test windows: first index i where end i + window_size - 1 >= split_idx
    start_test = max(0, split_idx - window_size + 1)
    test_scaled = full_scaled[start_test:]
    test_X = build_sequences(test_scaled, window_size)

    logger.info(
        "Preprocessed: n=%d train_seq=%d test_seq=%d full_seq=%d window=%d split_idx=%d",
        n,
        len(train_X),
        len(test_X),
        len(full_X),
        window_size,
        split_idx,
    )
    return train_X, test_X, full_X, scaler, frame, split_idx


def build_sequences(series: np.ndarray, window_size: int) -> np.ndarray:
    """Sliding windows of shape (num_samples, window_size, 1)."""
    if len(series) < window_size:
        return np.empty((0, window_size, 1))
    xs = []
    for i in range(len(series) - window_size + 1):
        xs.append(series[i : i + window_size])
    arr = np.array(xs, dtype=np.float32)
    return arr[..., np.newaxis]


def sequences_to_errors_timeline(
    full_norm_series: np.ndarray,
    window_size: int,
    reconstruction_errors: np.ndarray,
    offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map per-window errors to timeline indices (end of each window).
    offset: index in full series where first window of errors starts.
    """
    times = np.arange(offset + window_size - 1, offset + window_size - 1 + len(reconstruction_errors))
    return times, reconstruction_errors
