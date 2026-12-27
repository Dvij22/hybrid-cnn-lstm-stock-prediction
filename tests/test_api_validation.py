"""API boundary checks that do not start training."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import _normalize_period, _normalize_ticker, resolve_frontend_file


def test_normalize_ticker_rejects_parent_segments():
    with pytest.raises(HTTPException) as exc:
        _normalize_ticker("..AAPL")
    assert exc.value.status_code == 400


def test_normalize_period_accepts_yahoo_windows_and_rejects_unknown():
    assert _normalize_period("5Y") == "5y"
    with pytest.raises(HTTPException) as exc:
        _normalize_period("yesterday")
    assert exc.value.status_code == 400


def test_normalize_period_rejects_windows_too_short_for_the_embargoed_split():
    for period in ("1mo", "3mo", "6mo", "1y", "ytd"):
        with pytest.raises(HTTPException) as exc:
            _normalize_period(period)
        assert exc.value.status_code == 400


def test_resolve_frontend_file_blocks_path_escape(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("ok", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("nope", encoding="utf-8")

    assert resolve_frontend_file("index.html", dist) == (dist / "index.html").resolve()
    assert resolve_frontend_file("../secret.txt", dist) is None
