"""
Real-time style simulation: poll Yahoo Finance on an interval and emit price updates.
Used by the Streamlit dashboard for live-ish demos without WebSockets.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import numpy as np

from utils.config import STREAM_POLL_SECONDS
from utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class StreamAlert:
    """Simple alert payload when a point is flagged anomalous."""

    timestamp: datetime
    value: float
    score: float
    message: str = "Anomaly detected on streaming point"


@dataclass
class StreamingSimulator:
    """
    Background thread fetches the latest quote for a ticker periodically.
    Optionally scores each point with a callback (e.g. reconstruction error).
    """

    ticker: str
    interval_seconds: float = STREAM_POLL_SECONDS
    on_tick: Optional[Callable[[datetime, float], None]] = None
    on_alert: Optional[Callable[[StreamAlert], None]] = None
    _thread: Optional[threading.Thread] = field(default=None, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    history: list[tuple[datetime, float]] = field(default_factory=list)

    def _fetch_last_price(self) -> Optional[float]:
        try:
            import yfinance as yf

            t = yf.Ticker(self.ticker)
            df = t.history(period="5d", interval="1d", auto_adjust=True)
            if df.empty:
                fast = t.fast_info
                last = fast.get("last_price") or fast.get("previous_close")
                return float(last) if last is not None else None
            return float(df["Close"].iloc[-1])
        except Exception as exc:  # noqa: BLE001
            logger.exception("Streaming fetch failed: %s", exc)
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            price = self._fetch_last_price()
            ts = datetime.now(timezone.utc)
            if price is not None:
                self.history.append((ts, price))
                if self.on_tick:
                    try:
                        self.on_tick(ts, price)
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("on_tick callback error: %s", exc)
            wait = self.interval_seconds
            self._stop.wait(timeout=wait)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("Streaming simulator started for %s", self.ticker)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval_seconds + 2.0)
        logger.info("Streaming simulator stopped")

    def synthetic_walk(self, last_price: float, n: int = 1, sigma: float = 0.002) -> list[tuple[datetime, float]]:
        """Generate synthetic next prices (GBM-style) for offline demo."""
        out: list[tuple[datetime, float]] = []
        p = last_price
        for _ in range(n):
            shock = float(np.random.normal(0, sigma))
            p = max(p * (1.0 + shock), 1e-6)
            ts = datetime.now(timezone.utc)
            out.append((ts, p))
            self.history.append((ts, p))
        return out
