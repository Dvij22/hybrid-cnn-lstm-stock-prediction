"""Local API for the CNN-LSTM stock dashboard."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import ALLOWED_PERIODS, API_HOST, API_PORT, JOBS_DIR, PERIOD, TICKER
from src.market import fetch_india_board
from src.pipeline import run_forecast, run_pipeline
from src.registry import validate_ticker
from src.sentiment import fetch_news_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("cnn_lstm.api")
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
PERIOD_SET = set(ALLOWED_PERIODS)
FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"
POPULAR_TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "JPM"]
INDIA_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
]

app = FastAPI(title="Hybrid CNN-LSTM Stock Forecast")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_train_lock = threading.Lock()


class TrainRequest(BaseModel):
    ticker: str = Field(default=TICKER, min_length=1, max_length=20)
    period: str = Field(default=PERIOD, min_length=2, max_length=8)


class ForecastRequest(BaseModel):
    ticker: str = Field(default=TICKER, min_length=1, max_length=20)
    period: str | None = Field(default=None, min_length=2, max_length=8)
    skip_sentiment: bool = False


def _normalize_ticker(raw: str) -> str:
    try:
        return validate_ticker(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Enter a Yahoo Finance ticker such as AAPL or RELIANCE.NS.") from exc


def _forecast_client_error(exc: Exception) -> HTTPException:
    """Map known forecast failures to stable client messages."""
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail="No cached model for this ticker. Train first.")
    message = str(exc)
    if "Not enough price history" in message:
        return HTTPException(status_code=400, detail=message)
    if "training-period mean" in message:
        return HTTPException(status_code=400, detail="Cached drift model is incomplete. Retrain first.")
    if "feature contract" in message or "Retrain first" in message:
        return HTTPException(
            status_code=400,
            detail="Cached model does not match the current feature contract. Retrain first.",
        )
    if "too short for the embargoed split" in message or message.startswith("Period "):
        return HTTPException(
            status_code=400,
            detail="Use a period of 2y, 5y, 10y, or max so the train/val/test split has enough history.",
        )
    if "Yahoo Finance ticker" in message:
        return HTTPException(status_code=400, detail="Enter a Yahoo Finance ticker such as AAPL or RELIANCE.NS.")
    return HTTPException(status_code=400, detail="Forecast failed.")


def _normalize_period(raw: str) -> str:
    period = raw.strip().lower()
    if period not in PERIOD_SET:
        raise HTTPException(
            status_code=400,
            detail="Use a period of 2y, 5y, 10y, or max so the train/val/test split has enough history.",
        )
    return period


def resolve_frontend_file(full_path: str, dist_dir: Path | None = None) -> Path | None:
    """Return a file under the frontend dist root, or None if the path is unsafe or missing."""
    dist_root = (dist_dir or FRONTEND_DIST).resolve()
    candidate = (dist_root / full_path).resolve()
    try:
        candidate.relative_to(dist_root)
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


def _jobs_dir() -> Path:
    path = Path(JOBS_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _job_path(job_id: str) -> Path:
    return _jobs_dir() / f"{job_id}.json"


def _persist_job(job: dict) -> None:
    path = _job_path(job["id"])
    path.write_text(json.dumps(job, default=str) + "\n", encoding="utf-8")


def _load_job_from_disk(job_id: str) -> dict | None:
    path = _job_path(job_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _set_job(job_id: str, **fields) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {"id": job_id})
        job.update(fields)
        _persist_job(job)


def _run_job(job_id: str, ticker: str, period: str) -> None:
    def progress(stage: str, percent: int, detail: str) -> None:
        _set_job(job_id, status="running", stage=stage, percent=percent, detail=detail)

    acquired = _train_lock.acquire(blocking=False)
    if not acquired:
        _set_job(job_id, status="error", stage="error", percent=0, detail="Another training run is already in progress.")
        return

    try:
        _set_job(job_id, status="running", stage="starting", percent=1, detail=f"Starting a fresh {ticker} run")
        result = run_pipeline(
            ticker=ticker,
            period=period,
            skip_eda=False,
            skip_xai=True,
            skip_sentiment=False,
            show=False,
            save_artifacts=True,
            verbose_train=0,
            progress=progress,
        )
        _set_job(
            job_id,
            status="done",
            stage="done",
            percent=100,
            detail="Finished",
            result=result,
        )
    except ValueError as exc:
        logger.exception("Training job %s failed", job_id)
        message = str(exc) if str(exc).startswith("Not enough price history") else "Training failed."
        _set_job(job_id, status="error", stage="error", percent=0, detail=message, error=message)
    except Exception:
        logger.exception("Training job %s failed", job_id)
        _set_job(
            job_id,
            status="error",
            stage="error",
            percent=0,
            detail="Training failed.",
            error="Training failed.",
        )
    finally:
        _train_lock.release()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/tickers")
def tickers() -> dict:
    return {
        "default": TICKER,
        "popular": POPULAR_TICKERS,
        "india": INDIA_TICKERS,
        "period": PERIOD,
    }


@app.get("/api/news/{ticker}")
def news(ticker: str) -> dict:
    symbol = _normalize_ticker(ticker)
    bundle = fetch_news_bundle(symbol, max_articles=5)
    return {"ticker": symbol, **bundle}


@app.get("/api/market/india")
def india_market() -> dict:
    try:
        return fetch_india_board()
    except Exception as exc:
        logger.exception("Could not load Indian market quotes")
        raise HTTPException(status_code=502, detail="Could not load Indian market quotes.") from exc


@app.post("/api/forecast")
def forecast(payload: ForecastRequest) -> dict:
    ticker = _normalize_ticker(payload.ticker)
    period = _normalize_period(payload.period) if payload.period else None
    try:
        return run_forecast(
            ticker=ticker,
            period=period,
            skip_sentiment=payload.skip_sentiment,
            fetch_news=not payload.skip_sentiment,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.exception("Cached forecast failed for %s", ticker)
        raise _forecast_client_error(exc) from exc
    except Exception as exc:
        logger.exception("Cached forecast failed for %s", ticker)
        raise HTTPException(status_code=500, detail="Forecast failed.") from exc


@app.post("/api/jobs")
def start_job(payload: TrainRequest) -> dict:
    ticker = _normalize_ticker(payload.ticker)
    period = _normalize_period(payload.period)
    with _jobs_lock:
        busy = any(job.get("status") in {"queued", "running"} for job in _jobs.values())
    if busy or _train_lock.locked():
        raise HTTPException(status_code=409, detail="A model is already training. Wait for that run to finish.")

    job_id = uuid.uuid4().hex
    _set_job(
        job_id,
        id=job_id,
        status="queued",
        stage="queued",
        percent=0,
        detail=f"Queued a fresh {ticker} training run",
        ticker=ticker,
        period=period,
        result=None,
        error=None,
    )
    thread = threading.Thread(target=_run_job, args=(job_id, ticker, period), daemon=True)
    thread.start()
    return {"id": job_id, "ticker": ticker, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    if not JOB_ID_PATTERN.match(job_id):
        raise HTTPException(status_code=404, detail="Unknown training job.")
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            job = _load_job_from_disk(job_id)
            if job is not None:
                _jobs[job_id] = job
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown training job.")
        return {
            "id": job["id"],
            "ticker": job["ticker"],
            "status": job["status"],
            "stage": job["stage"],
            "percent": job["percent"],
            "detail": job["detail"],
            "error": job.get("error"),
            "result": job.get("result") if job["status"] == "done" else None,
        }


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        if full_path:
            safe_file = resolve_frontend_file(full_path)
            if safe_file is not None:
                return FileResponse(safe_file)
            try:
                (FRONTEND_DIST / full_path).resolve().relative_to(FRONTEND_DIST.resolve())
            except ValueError:
                raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("CNN_LSTM_API_PORT", API_PORT))
    uvicorn.run("api:app", host=API_HOST, port=port, reload=False)
