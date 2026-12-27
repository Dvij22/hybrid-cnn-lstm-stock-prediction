"""SHAP sample-size guards that do not train a network."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import shap_sample_sizes


def test_shap_sample_sizes_cap_to_available_train_and_test_rows():
    assert shap_sample_sizes(40, 12) == (40, 12)
    assert shap_sample_sizes(100, 80) == (80, 60)


def test_shap_sample_sizes_reject_empty_splits():
    with pytest.raises(ValueError, match="at least one training window"):
        shap_sample_sizes(0, 10)
