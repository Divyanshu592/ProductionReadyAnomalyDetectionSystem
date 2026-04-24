"""FastAPI service for anomaly scoring."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import PredictRequest, PredictResponse
from api.services import predict_anomalies_from_values
from utils.config import API_TITLE, API_VERSION, ARTIFACTS_DIR
from utils.logging_config import setup_logging

logger = setup_logging("api")

app = FastAPI(title=API_TITLE, version=API_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": API_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """
    Score a univariate series using a trained autoencoder on disk.
    Labels are per sliding window (aligned to the end index of each window).
    """
    artifacts = Path(ARTIFACTS_DIR)
    try:
        out = predict_anomalies_from_values(
            values=req.values,
            model_kind=req.model,
            k_sigma=req.k_sigma,
            percentile=req.percentile,
            use_statistical=req.use_statistical,
            use_percentile=req.use_percentile,
            artifacts_dir=artifacts,
        )
    except FileNotFoundError as exc:
        logger.warning("Model artifact missing: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Trained model or scaler not found. Train models via the dashboard first.",
        ) from exc
    except ValueError as exc:
        logger.info("Validation error on /predict: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected /predict failure")
        raise HTTPException(status_code=500, detail="Internal scoring error") from exc

    return PredictResponse(
        anomaly_scores=out["anomaly_scores"],
        anomaly_labels=out["anomaly_labels"],
        window_size=out["window_size"],
        timestep_end_indices=out["timestep_end_indices"],
        thresholds=out["thresholds"],
        model=out["model"],
        message=None,
    )
