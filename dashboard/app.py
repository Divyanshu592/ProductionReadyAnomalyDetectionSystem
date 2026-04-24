"""
Interactive Streamlit dashboard: Yahoo Finance default data, CSV upload,
LSTM/GRU training, calibrated anomaly overlays, model comparison, and stream demo.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure project root on path for `docker run` / local execution
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.data_loader import (  # noqa: E402
    fetch_yahoo_series,
    load_user_csv,
    preprocess_series,
)
from models.training import (  # noqa: E402
    AnomalyModelBundle,
    predict_reconstruction,
    save_bundle,
    train_autoencoder,
)
from utils.config import ARTIFACTS_DIR, DEFAULT_WINDOW_SIZE  # noqa: E402
from utils.logging_config import setup_logging  # noqa: E402
from utils.thresholds import calibrate_on_train_apply_to_series, compute_reconstruction_errors  # noqa: E402
from utils.streaming import StreamAlert, StreamingSimulator  # noqa: E402

logger = setup_logging("dashboard")

TICKERS = ["^GSPC", "AAPL", "TSLA", "MSFT", "GOOGL", "NVDA", "AMZN", "META", "JPM", "XOM"]
PERIODS = ["2y", "5y", "10y", "max"]


def _init_session() -> None:
    defaults = {
        "raw_df": None,
        "frame": None,
        "train_X": None,
        "test_X": None,
        "full_X": None,
        "scaler": None,
        "split_idx": None,
        "window_size": DEFAULT_WINDOW_SIZE,
        "lstm_model": None,
        "gru_model": None,
        "hist_lstm": None,
        "hist_gru": None,
        "train_err_lstm": None,
        "train_err_gru": None,
        "full_err_lstm": None,
        "full_err_gru": None,
        "ticker": "^GSPC",
        "stream_alerts": [],
        "stream_sim": None,
        "stream_buffer": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _load_yahoo(ticker: str, period: str) -> pd.DataFrame:
    return fetch_yahoo_series(ticker=ticker, period=period, feature_col="Close")


def _plot_loss_comparison(hist_lstm, hist_gru) -> go.Figure:
    fig = go.Figure()
    if hist_lstm is not None:
        fig.add_trace(
            go.Scatter(
                y=hist_lstm.history["loss"],
                name="LSTM train",
                mode="lines",
            )
        )
        if "val_loss" in hist_lstm.history:
            fig.add_trace(
                go.Scatter(
                    y=hist_lstm.history["val_loss"],
                    name="LSTM val",
                    mode="lines",
                    line=dict(dash="dash"),
                )
            )
    if hist_gru is not None:
        fig.add_trace(
            go.Scatter(
                y=hist_gru.history["loss"],
                name="GRU train",
                mode="lines",
            )
        )
        if "val_loss" in hist_gru.history:
            fig.add_trace(
                go.Scatter(
                    y=hist_gru.history["val_loss"],
                    name="GRU val",
                    mode="lines",
                    line=dict(dash="dash"),
                )
            )
    fig.update_layout(
        title="Training loss comparison",
        xaxis_title="Epoch",
        yaxis_title="MSE",
        template="plotly_dark",
        height=420,
    )
    return fig


def _plot_reconstruction_errors(
    end_idx: np.ndarray,
    err_lstm: np.ndarray | None,
    err_gru: np.ndarray | None,
    title: str = "Reconstruction error (full series)",
) -> go.Figure:
    fig = go.Figure()
    if err_lstm is not None:
        fig.add_trace(go.Scatter(x=end_idx, y=err_lstm, name="LSTM", mode="lines"))
    if err_gru is not None:
        fig.add_trace(go.Scatter(x=end_idx, y=err_gru, name="GRU", mode="lines"))
    fig.update_layout(
        title=title,
        xaxis_title="Series index (end of window)",
        yaxis_title="MSE",
        template="plotly_dark",
        height=400,
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Anomaly Detection", layout="wide", initial_sidebar_state="expanded")
    _init_session()

    st.title("Production-ready time-series anomaly detection")
    st.caption("LSTM vs GRU autoencoders · Yahoo Finance default · optional CSV upload")

    with st.sidebar:
        st.header("Data")
        source = st.radio("Source", ["Yahoo Finance (default)", "Upload CSV"], index=0)
        ticker = st.selectbox("Ticker / index", TICKERS, index=TICKERS.index(st.session_state["ticker"]))
        period = st.selectbox("History period", PERIODS, index=1)
        uploaded = st.file_uploader("CSV file (optional if using Yahoo)", type=["csv"])

        st.header("Preprocessing")
        window_size = st.slider("Window size", min_value=20, max_value=120, value=int(st.session_state["window_size"]))
        train_split = st.slider("Train split", 0.6, 0.95, 0.8, 0.05)

        st.header("Training")
        epochs = st.slider("Epochs", 5, 80, 35)
        batch_size = st.select_slider("Batch size", options=[16, 32, 64, 128], value=32)

        st.header("Thresholds (calibrated on train errors)")
        k_sigma = st.slider("k (mean + k·σ)", 0.5, 6.0, 3.0, 0.1)
        pct = st.slider("Percentile on train errors", 90.0, 99.9, 99.0, 0.1)
        use_stat = st.checkbox("Use statistical threshold", value=True)
        use_pct = st.checkbox("Use percentile threshold", value=True)

        st.header("Model view")
        model_choice = st.radio("Active model overlay", ["LSTM", "GRU"], horizontal=True)

        st.header("Streaming demo")
        stream_interval = st.number_input("Poll interval (s)", min_value=3.0, max_value=120.0, value=8.0)

    # Load / refresh data
    try:
        if source == "Upload CSV" and uploaded is not None:
            raw = load_user_csv(uploaded.getvalue())
            st.session_state["ticker"] = "UPLOAD"
        else:
            raw = _load_yahoo(ticker, period)
            st.session_state["ticker"] = ticker

        st.session_state["raw_df"] = raw
        train_X, _test_X, full_X, scaler, frame, split_idx = preprocess_series(
            raw, window_size=window_size, train_split=train_split
        )
        st.session_state.update(
            {
                "frame": frame,
                "train_X": train_X,
                "full_X": full_X,
                "scaler": scaler,
                "split_idx": split_idx,
                "window_size": window_size,
            }
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Data load failed")
        st.error(f"Data error: {exc}")
        st.stop()

    frame: pd.DataFrame = st.session_state["frame"]
    train_X = st.session_state["train_X"]
    full_X = st.session_state["full_X"]
    scaler = st.session_state["scaler"]
    split_idx = int(st.session_state["split_idx"])
    ws = int(st.session_state["window_size"])

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Rows", len(frame))
    col_b.metric("Train windows", len(train_X))
    col_c.metric("Full windows", len(full_X))

    # Price series
    idx = frame.index if isinstance(frame.index, pd.DatetimeIndex) else pd.RangeIndex(len(frame))
    fig_price = go.Figure()
    fig_price.add_trace(
        go.Scatter(
            x=idx,
            y=frame["value"],
            name="Series",
            mode="lines",
            line=dict(color="#38bdf8"),
        )
    )
    try:
        split_x = idx[split_idx] if len(idx) > split_idx else None
        if split_x is not None:
            fig_price.add_vline(
                x=split_x,
                line_width=1,
                line_dash="dash",
                line_color="orange",
                annotation_text="Train/test split",
            )
    except Exception:  # noqa: BLE001
        pass
    fig_price.update_layout(template="plotly_dark", height=360, title="Input time series (raw)")
    st.plotly_chart(fig_price, use_container_width=True)

    st.subheader("Train & persist models")
    b1, b2, b3 = st.columns(3)
    train_lstm = b1.button("Train LSTM + save", type="primary")
    train_gru = b2.button("Train GRU + save", type="primary")
    train_both = b3.button("Train both sequentially")

    try:
        if train_lstm and len(train_X) > 0:
            with st.spinner("Training LSTM…"):
                m, h = train_autoencoder(
                    "lstm",
                    train_X,
                    window_size=ws,
                    epochs=epochs,
                    batch_size=batch_size,
                )
                st.session_state["lstm_model"] = m
                st.session_state["hist_lstm"] = h
                ytr, _ = predict_reconstruction(m, train_X)
                st.session_state["train_err_lstm"] = compute_reconstruction_errors(train_X, ytr)
                yf, _ = predict_reconstruction(m, full_X)
                st.session_state["full_err_lstm"] = compute_reconstruction_errors(full_X, yf)
                extra = {
                    "train_mse_mean": float(np.mean(st.session_state["train_err_lstm"])),
                    "train_mse_std": float(np.std(st.session_state["train_err_lstm"])),
                    "ticker": st.session_state["ticker"],
                    "period": period,
                }
                save_bundle(m, scaler, "lstm", ws, extra_meta=extra, artifacts_dir=ARTIFACTS_DIR)
            st.success("LSTM trained and saved to artifacts/")

        if train_gru and len(train_X) > 0:
            with st.spinner("Training GRU…"):
                m, h = train_autoencoder(
                    "gru",
                    train_X,
                    window_size=ws,
                    epochs=epochs,
                    batch_size=batch_size,
                )
                st.session_state["gru_model"] = m
                st.session_state["hist_gru"] = h
                ytr, _ = predict_reconstruction(m, train_X)
                st.session_state["train_err_gru"] = compute_reconstruction_errors(train_X, ytr)
                yf, _ = predict_reconstruction(m, full_X)
                st.session_state["full_err_gru"] = compute_reconstruction_errors(full_X, yf)
                extra = {
                    "train_mse_mean": float(np.mean(st.session_state["train_err_gru"])),
                    "train_mse_std": float(np.std(st.session_state["train_err_gru"])),
                    "ticker": st.session_state["ticker"],
                    "period": period,
                }
                save_bundle(m, scaler, "gru", ws, extra_meta=extra, artifacts_dir=ARTIFACTS_DIR)
            st.success("GRU trained and saved to artifacts/")

        if train_both and len(train_X) > 0:
            with st.spinner("Training LSTM then GRU…"):
                m1, h1 = train_autoencoder("lstm", train_X, window_size=ws, epochs=epochs, batch_size=batch_size)
                st.session_state["lstm_model"] = m1
                st.session_state["hist_lstm"] = h1
                ytr1, _ = predict_reconstruction(m1, train_X)
                te1 = compute_reconstruction_errors(train_X, ytr1)
                st.session_state["train_err_lstm"] = te1
                yf1, _ = predict_reconstruction(m1, full_X)
                st.session_state["full_err_lstm"] = compute_reconstruction_errors(full_X, yf1)
                save_bundle(
                    m1,
                    scaler,
                    "lstm",
                    ws,
                    extra_meta={
                        "train_mse_mean": float(np.mean(te1)),
                        "train_mse_std": float(np.std(te1)),
                        "ticker": st.session_state["ticker"],
                        "period": period,
                    },
                    artifacts_dir=ARTIFACTS_DIR,
                )

                m2, h2 = train_autoencoder("gru", train_X, window_size=ws, epochs=epochs, batch_size=batch_size)
                st.session_state["gru_model"] = m2
                st.session_state["hist_gru"] = h2
                ytr2, _ = predict_reconstruction(m2, train_X)
                te2 = compute_reconstruction_errors(train_X, ytr2)
                st.session_state["train_err_gru"] = te2
                yf2, _ = predict_reconstruction(m2, full_X)
                st.session_state["full_err_gru"] = compute_reconstruction_errors(full_X, yf2)
                save_bundle(
                    m2,
                    scaler,
                    "gru",
                    ws,
                    extra_meta={
                        "train_mse_mean": float(np.mean(te2)),
                        "train_mse_std": float(np.std(te2)),
                        "ticker": st.session_state["ticker"],
                        "period": period,
                    },
                    artifacts_dir=ARTIFACTS_DIR,
                )
            st.success("Both models trained and saved.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training failed")
        st.error(f"Training error: {exc}")

    # Comparison section
    st.subheader("Evaluation & comparison")
    if st.session_state["hist_lstm"] is not None or st.session_state["hist_gru"] is not None:
        st.plotly_chart(
            _plot_loss_comparison(st.session_state["hist_lstm"], st.session_state["hist_gru"]),
            use_container_width=True,
        )

    end_idx = np.arange(ws - 1, ws - 1 + len(full_X))
    if st.session_state["full_err_lstm"] is not None or st.session_state["full_err_gru"] is not None:
        st.plotly_chart(
            _plot_reconstruction_errors(
                end_idx,
                st.session_state["full_err_lstm"],
                st.session_state["full_err_gru"],
            ),
            use_container_width=True,
        )

    # Anomaly overlay
    st.subheader("Anomaly detection visualization")
    kind = "lstm" if model_choice == "LSTM" else "gru"
    train_err = st.session_state["train_err_lstm"] if kind == "lstm" else st.session_state["train_err_gru"]
    full_err = st.session_state["full_err_lstm"] if kind == "lstm" else st.session_state["full_err_gru"]

    if train_err is None or full_err is None:
        st.info("Train at least one model to see anomaly overlays and metrics.")
    else:
        labels, meta_thr = calibrate_on_train_apply_to_series(
            train_err,
            full_err,
            k_sigma=k_sigma,
            percentile=pct,
            use_statistical=use_stat,
            use_percentile=use_pct,
        )
        st.json(meta_thr)

        anomaly_positions = end_idx[labels == 1]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=idx, y=frame["value"], name="Price", mode="lines"))
        if len(anomaly_positions) > 0:
            # map index to x for datetime or range
            xs = []
            ys = []
            for pos in anomaly_positions:
                p = int(pos)
                if p < 0 or p >= len(frame):
                    continue
                xs.append(idx[p] if hasattr(idx, "__getitem__") else p)
                ys.append(float(frame["value"].iloc[p]))
            fig2.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    name="Anomaly",
                    marker=dict(color="#f43f5e", size=10, symbol="x"),
                )
            )
        fig2.update_layout(template="plotly_dark", height=400, title=f"Anomalies ({model_choice})")
        st.plotly_chart(fig2, use_container_width=True)

        # Simple comparison table
        mrows = []
        if st.session_state["full_err_lstm"] is not None:
            mrows.append(
                {
                    "model": "LSTM",
                    "mean_full_err": float(np.mean(st.session_state["full_err_lstm"])),
                    "max_full_err": float(np.max(st.session_state["full_err_lstm"])),
                }
            )
        if st.session_state["full_err_gru"] is not None:
            mrows.append(
                {
                    "model": "GRU",
                    "mean_full_err": float(np.mean(st.session_state["full_err_gru"])),
                    "max_full_err": float(np.max(st.session_state["full_err_gru"])),
                }
            )
        if mrows:
            st.dataframe(pd.DataFrame(mrows), use_container_width=True)

    st.divider()
    st.subheader("Streaming simulation & alerts")
    st.caption(
        "Streamlit runs a single Python thread — use manual ticks instead of background threads. "
        f"Default poll hint: {stream_interval:.0f}s between Yahoo pulls if you automate outside the UI."
    )

    c1, c2, c3 = st.columns(3)
    poll_yahoo = c1.button("Append latest Yahoo close (one tick)")
    reset_buf = c2.button("Reset stream buffer from series")
    synth = c3.button("Inject synthetic shock ticks")

    def _score_tail_buffer(buf: list[float], mdl, te: np.ndarray | None) -> tuple[float | None, bool]:
        if mdl is None or te is None or len(buf) < ws:
            return None, False
        arr = np.asarray(buf[-ws:], dtype=np.float64).reshape(-1, 1)
        scaled = scaler.transform(arr).reshape(1, ws, 1)
        yp = mdl.predict(scaled, verbose=0)
        err = float(np.mean((scaled - yp) ** 2))
        t_stat = float(np.mean(te) + k_sigma * np.std(te))
        return err, err > t_stat

    mdl_active = st.session_state["lstm_model"] if model_choice == "LSTM" else st.session_state["gru_model"]
    te_active = st.session_state["train_err_lstm"] if model_choice == "LSTM" else st.session_state["train_err_gru"]

    if reset_buf or st.session_state["stream_buffer"] is None:
        st.session_state["stream_buffer"] = frame["value"].tolist()[-max(ws * 5, ws + 1) :]

    if poll_yahoo:
        try:
            import yfinance as yf

            sym = ticker if ticker != "UPLOAD" else "^GSPC"
            df = yf.download(sym, period="5d", interval="1d", progress=False, auto_adjust=True)
            if df.empty:
                st.error("Yahoo returned no rows for latest tick.")
            else:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
                px = float(df["Close"].iloc[-1])
                st.session_state["stream_buffer"].append(px)
                err, is_anom = _score_tail_buffer(st.session_state["stream_buffer"], mdl_active, te_active)
                if is_anom and err is not None:
                    st.session_state["stream_alerts"].append(
                        StreamAlert(
                            datetime.now(timezone.utc),
                            px,
                            err,
                            "Streaming anomaly (statistical threshold on train calibration)",
                        )
                    )
                st.success(f"Appended close={px:.4f} recon_mse={err}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Poll failed: {exc}")

    if synth:
        last = float(st.session_state["stream_buffer"][-1])
        sim_obj = StreamingSimulator(ticker="^GSPC", interval_seconds=9999.0)
        pts = sim_obj.synthetic_walk(last, n=3, sigma=0.04)
        for _, p in pts:
            st.session_state["stream_buffer"].append(p)
        err, is_anom = _score_tail_buffer(st.session_state["stream_buffer"], mdl_active, te_active)
        if is_anom and err is not None:
            st.session_state["stream_alerts"].append(
                StreamAlert(
                    datetime.now(timezone.utc),
                    float(pts[-1][1]),
                    err,
                    "Synthetic shock flagged",
                )
            )
        st.success(f"Synthetic closes appended: {[p for _, p in pts]} | tail recon_mse={err}")

    st.line_chart(pd.Series(st.session_state["stream_buffer"], name="stream_buffer"))

    for a in st.session_state.get("stream_alerts", [])[-8:]:
        st.warning(f"{a.timestamp.isoformat()} | {a.message} | value={a.value:.4f} score={a.score:.6f}")

    st.divider()
    st.markdown(
        "**API:** `POST /predict` with JSON body `values`, `model`, `k_sigma`, `percentile` — "
        f"see README. Artifacts: `{AnomalyModelBundle.paths_for('lstm').model_path.parent}`"
    )


if __name__ == "__main__":
    main()
