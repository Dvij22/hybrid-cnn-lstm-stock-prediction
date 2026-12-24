"""Local API for the CNN-LSTM stock dashboard."""

from __future__ import annotations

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

from config import API_HOST, API_PORT, PERIOD, TICKER
from src.market import fetch_india_board
from src.pipeline import run_pipeline
from src.sentiment import fetch_news_bundle

TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-^=]{1,20}$")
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


def _normalize_ticker(raw: str) -> str:
    ticker = raw.strip().upper()
    if not TICKER_PATTERN.match(ticker):
        raise HTTPException(status_code=400, detail="Enter a Yahoo Finance ticker such as AAPL or RELIANCE.NS.")
    return ticker


def _set_job(job_id: str, **fields) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {})
        job.update(fields)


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
            skip_xai=False,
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
    except Exception as exc:
        _set_job(job_id, status="error", stage="error", percent=0, detail=str(exc), error=str(exc))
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
        raise HTTPException(status_code=502, detail=f"Could not load Indian market quotes: {exc}") from exc


@app.post("/api/jobs")
def start_job(payload: TrainRequest) -> dict:
    ticker = _normalize_ticker(payload.ticker)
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
        period=payload.period,
        result=None,
        error=None,
    )
    thread = threading.Thread(target=_run_job, args=(job_id, ticker, payload.period), daemon=True)
    thread.start()
    return {"id": job_id, "ticker": ticker, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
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
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("CNN_LSTM_API_PORT", API_PORT))
    uvicorn.run("api:app", host=API_HOST, port=port, reload=False)
