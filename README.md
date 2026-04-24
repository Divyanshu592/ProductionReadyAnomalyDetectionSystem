# Production-ready time-series anomaly detection

Deep learning autoencoders (**LSTM** and **GRU**) for univariate anomaly detection on financial (and other) time series, with:

- **Default data**: if no CSV is uploaded, historical daily data is pulled from **Yahoo Finance** via `yfinance` (default **S&P 500** `^GSPC`, 2–5+ years configurable).
- **Streamlit** dashboard: training, comparison plots, calibrated thresholds, anomaly overlays, streaming-style tick simulation, multi-ticker selection.
- **FastAPI** `/predict` endpoint returning anomaly scores and labels.
- **Docker** + **docker-compose** + **Jenkins** pipeline (build → test → deploy hook).

## Repository layout

| Path | Role |
|------|------|
| `data/` | Yahoo/CSV loading, missing-value handling, MinMax scaling, sliding windows |
| `models/` | LSTM/GRU autoencoder definitions, training, persistence (`artifacts/`) |
| `api/` | FastAPI app, Pydantic schemas, scoring service |
| `dashboard/` | Streamlit UI |
| `utils/` | Config, logging, thresholds, streaming helpers |
| `tests/` | Pytest unit/API tests |
| `artifacts/` | Saved `.keras` models, `joblib` scalers, JSON metadata (created at runtime) |

## Quick start (local)

**Prerequisites:** Python 3.11+, pip.

```powershell
cd c:\Users\divyanpa\Downloads\ProductionReadyAnomalyDetectionSystem
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
```

### Streamlit dashboard

```powershell
streamlit run dashboard/app.py
```

Open the printed URL (default `http://localhost:8501`). Use the sidebar to pick **Yahoo Finance** (default `^GSPC`) or **Upload CSV**, set window size / epochs, then **Train LSTM**, **Train GRU**, or **Train both**. Models and scalers are written under `artifacts/`.

### FastAPI

```powershell
python run_api.py
```

Or:

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**`POST /predict`** (JSON):

```json
{
  "values": [100.0, 101.2, "... at least window_size points ..."],
  "model": "lstm",
  "k_sigma": 3.0,
  "percentile": 99.0,
  "use_statistical": true,
  "use_percentile": true
}
```

Response includes `anomaly_scores`, `anomaly_labels` (per sliding window, aligned to `timestep_end_indices`), and `thresholds`. **Train models first** via the dashboard (or your own script) so `artifacts/lstm_autoencoder.keras` / `gru_autoencoder.keras` exist; otherwise `/predict` returns **503**.

### Tests

```powershell
python -m pytest -q
```

## Docker

Build:

```powershell
docker build -t anomaly-detection:latest .
```

Run **dashboard** and **API** together:

```powershell
docker compose up --build
```

- Dashboard: `http://localhost:8501`
- API: `http://localhost:8000` (`GET /health`, `POST /predict`)

`./artifacts` and `./logs` are mounted volumes so trained weights survive container restarts.

## Jenkins

The included `Jenkinsfile` runs:

1. **Checkout**
2. **Build** Docker image tagged `anomaly-detection:${BUILD_NUMBER}`
3. **Test** — `docker run ... python -m pytest -q`
4. **Deploy** (only on `main`/`master`) — optional `docker push` when `DOCKER_REGISTRY` is set

Point Jenkins at this repository and ensure the agent has Docker available.

## Methodology (finance-oriented)

1. **Series**: primary feature is **Close** (Yahoo) or first numeric column (CSV).
2. **Cleaning**: coerce to numeric, forward/backward fill, drop remaining NaNs.
3. **Normalization**: `MinMaxScaler` on the full series (fit on all available history for this training job).
4. **Windows**: length-`window_size` sliding windows, shape `(N, window_size, 1)`.
5. **Model**: stacked encoder–decoder autoencoder; anomaly score = **per-window MSE reconstruction error**.
6. **Thresholds** (dashboard): calibrate on **training** reconstruction errors only, then apply to the full series (**statistical** `mean + kσ` and/or **percentile**). The API applies thresholds to the **provided** batch’s errors (suitable when the payload is a long monitoring window).

## Notes

- **TensorFlow CPU** is pinned in `requirements.txt` for broad deployment; swap to `tensorflow` if you need GPU.
- Yahoo Finance is a third-party data source; respect their terms of use and rate limits.
- For strict production deployment, add authentication to the API, secret management, model versioning, and drift monitoring—the codebase is structured to extend in those directions.

## License

Use and modify freely for internal or research purposes; verify compliance with Yahoo Finance / TensorFlow / your organization’s policies before production use.
