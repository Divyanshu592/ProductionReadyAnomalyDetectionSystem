"""Central configuration for paths, training defaults, and API settings."""

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "artifacts"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"

DEFAULT_TICKER: Final[str] = "^GSPC"
DEFAULT_PERIOD: Final[str] = "5y"
MIN_FETCH_PERIOD: Final[str] = "2y"

# Sliding window / sequence length
DEFAULT_WINDOW_SIZE: Final[int] = 60
DEFAULT_TRAIN_SPLIT: Final[float] = 0.8

# Model hyperparameters
DEFAULT_EPOCHS: Final[int] = 40
DEFAULT_BATCH_SIZE: Final[int] = 32
DEFAULT_LATENT_DIM: Final[int] = 32
DEFAULT_LEARNING_RATE: Final[float] = 1e-3

# Threshold defaults
DEFAULT_K_SIGMA: Final[float] = 3.0
DEFAULT_PERCENTILE: Final[float] = 99.0

# API
API_TITLE: Final[str] = "Time-Series Anomaly Detection API"
API_VERSION: Final[str] = "1.0.0"

# Streaming simulation
STREAM_POLL_SECONDS: Final[float] = 5.0


class Settings:
    """Runtime settings object (can be extended for env overrides)."""

    def __init__(self) -> None:
        self.project_root = PROJECT_ROOT
        self.artifacts_dir = ARTIFACTS_DIR
        self.logs_dir = LOGS_DIR
        self.default_ticker = DEFAULT_TICKER
        self.default_period = DEFAULT_PERIOD
        self.window_size = DEFAULT_WINDOW_SIZE
        self.train_split = DEFAULT_TRAIN_SPLIT

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
