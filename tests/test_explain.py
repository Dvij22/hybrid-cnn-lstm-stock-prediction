"""SHAP sample-size guards that do not train a network."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import confidence_from_band, shap_sample_sizes


def test_shap_sample_sizes_cap_to_available_train_and_test_rows():
    assert shap_sample_sizes(40, 12) == (40, 12)
    assert shap_sample_sizes(100, 80) == (80, 60)


def test_shap_sample_sizes_reject_empty_splits():
    with pytest.raises(ValueError, match="at least one training window"):
        shap_sample_sizes(0, 10)


def test_confidence_from_band_uses_percent_of_price():
    assert confidence_from_band(100.0, 99.5, 100.5) == "low"
    assert confidence_from_band(100.0, 98.0, 101.0) == "moderate"
    assert confidence_from_band(2500.0, 2400.0, 2600.0) == "high"
