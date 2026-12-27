"""Residual conformal bands for reconstructed price forecasts."""

from __future__ import annotations

import numpy as np

from config import CONFORMAL_ALPHA
from src.features import reconstruct_closes


def conformal_quantile(residuals, alpha: float = CONFORMAL_ALPHA) -> float:
    """Finite-sample absolute-residual quantile used as a one-step band width."""
    values = np.abs(np.asarray(residuals, dtype=float).reshape(-1))
    if len(values) == 0:
        raise ValueError("Conformal bands need at least one residual.")
    rank = int(np.ceil((len(values) + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), len(values))
    return float(np.partition(values, rank - 1)[rank - 1])


def widen_residual_band(quantile: float, horizon: int) -> float:
    """Widen a one-step residual band with the square root of the forecast horizon."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1.")
    return float(quantile) * float(np.sqrt(horizon))


def return_band(prev_close, predicted_return, width: float) -> dict[str, float]:
    """Convert a symmetric return band into reconstructed price bounds."""
    previous = float(prev_close)
    center = float(predicted_return)
    low = float(reconstruct_closes(previous, center - width))
    high = float(reconstruct_closes(previous, center + width))
    price = float(reconstruct_closes(previous, center))
    return {
        "price": price,
        "low": min(low, high),
        "high": max(low, high),
        "width": float(width),
    }
