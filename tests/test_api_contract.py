"""API contract checks that use a fake pipeline and never train."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api


def _fake_result(ticker: str = "AAPL") -> dict:
    return {
        "ticker": ticker,
        "period": "5y",
        "champion": "persistence",
        "metrics": {"r2": 0.1, "mape": 1.0, "mae": 1.0, "directional_accuracy": 50.0},
        "forecast": {"predictions": [], "articles": []},
        "disclaimer": "This is a learning project, not investment advice.",
    }


def test_forecast_endpoint_loads_the_cached_pipeline(monkeypatch):
    def fake_forecast(ticker, period=None, skip_sentiment=False, fetch_news=True):
        return {
            "ticker": ticker,
            "period": period or "5y",
            "champion": "ridge",
            "cached": True,
            "forecast": {"predictions": [{"day": 1, "price": 101.0, "low": 99.0, "high": 103.0}]},
            "disclaimer": "This is a learning project, not investment advice.",
        }

    monkeypatch.setattr(api, "run_forecast", fake_forecast)
    client = TestClient(api.app)
    response = client.post("/api/forecast", json={"ticker": "aapl", "skip_sentiment": True})
    assert response.status_code == 200
    payload = response.json()
    assert payload["ticker"] == "AAPL"
    assert payload["cached"] is True
    assert payload["forecast"]["predictions"][0]["low"] == 99.0


def test_forecast_endpoint_rejects_invalid_tickers():
    client = TestClient(api.app)
    response = client.post("/api/forecast", json={"ticker": "..AAPL"})
    assert response.status_code == 400


def test_forecast_endpoint_sanitizes_internal_value_errors(monkeypatch):
    def boom(*_args, **_kwargs):
        raise ValueError("secret path D:/models/leak and stack details")

    monkeypatch.setattr(api, "run_forecast", boom)
    client = TestClient(api.app)
    response = client.post("/api/forecast", json={"ticker": "AAPL"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Forecast failed."
    assert "secret path" not in response.text


def test_forecast_endpoint_returns_404_when_no_cache(monkeypatch):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("No cached model for AAPL. Train first.")

    monkeypatch.setattr(api, "run_forecast", missing)
    client = TestClient(api.app)
    response = client.post("/api/forecast", json={"ticker": "AAPL"})
    assert response.status_code == 404


def test_training_job_persists_status_to_disk(monkeypatch, tmp_path):
    def fake_pipeline(**kwargs):
        progress = kwargs.get("progress")
        if progress:
            progress("training", 50, "fake train")
        return _fake_result(kwargs["ticker"])

    monkeypatch.setattr(api, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(api, "run_pipeline", fake_pipeline)
    api._jobs.clear()

    client = TestClient(api.app)
    started = client.post("/api/jobs", json={"ticker": "MSFT", "period": "5y"})
    assert started.status_code == 200
    job_id = started.json()["id"]

    payload = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {"done", "error"}:
            break
        time.sleep(0.05)

    assert payload is not None
    assert payload["status"] == "done"
    assert payload["result"]["ticker"] == "MSFT"
    job_file = tmp_path / "jobs" / f"{job_id}.json"
    assert job_file.is_file()

    api._jobs.clear()
    restored = client.get(f"/api/jobs/{job_id}")
    assert restored.status_code == 200
    assert restored.json()["status"] == "done"
    assert restored.json()["result"]["champion"] == "persistence"
