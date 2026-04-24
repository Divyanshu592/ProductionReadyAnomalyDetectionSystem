"""Pydantic request/response models for the prediction API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Raw univariate time-series; must be long enough to form at least one window."""

    values: list[float] = Field(..., description="Ordered observations (e.g. daily closes)")
    model: Literal["lstm", "gru"] = Field("lstm", description="Which trained autoencoder to use")
    k_sigma: float = Field(3.0, ge=0.0, le=20.0)
    percentile: float = Field(99.0, ge=50.0, le=100.0)
    use_statistical: bool = True
    use_percentile: bool = True

    @field_validator("values")
    @classmethod
    def non_empty(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("values must be non-empty")
        return v


class PredictResponse(BaseModel):
    anomaly_scores: list[float]
    anomaly_labels: list[int]
    window_size: int
    timestep_end_indices: list[int]
    thresholds: dict[str, float]
    model: str
    message: Optional[str] = None
