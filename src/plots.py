"""Exploratory charts for price, RSI, and feature correlation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

EDA_CORR_COLS = ["Close", "Volume", "Log_Return", "RSI_14", "ATR_14"]
EDA_RECENT_DAYS = 200


def build_eda_payload(df: pd.DataFrame, recent_days: int = EDA_RECENT_DAYS) -> dict:
    """Return correlation values and recent price/RSI points for the UI."""
    corr = df[EDA_CORR_COLS].corr()
    recent = df.tail(recent_days)
    return {
        "correlation": {
            "labels": EDA_CORR_COLS,
            "matrix": [[round(float(corr.loc[row, col]), 3) for col in EDA_CORR_COLS] for row in EDA_CORR_COLS],
        },
        "recent": [
            {
                "date": idx.strftime("%Y-%m-%d"),
                "close": round(float(row["Close"]), 2),
                "rsi": round(float(row["RSI_14"]), 2),
            }
            for idx, row in recent.iterrows()
        ],
    }


def perform_eda(df: pd.DataFrame, ticker: str, output_dir: Path, show: bool = True) -> Path:
    """Save a correlation heatmap and a recent price/RSI chart."""
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(22, 6))

    sns.heatmap(df[EDA_CORR_COLS].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=axes[0])
    axes[0].set_title("Feature Correlation Heatmap")

    axes[1].plot(df.index[-EDA_RECENT_DAYS:], df["Close"].tail(EDA_RECENT_DAYS), color="black", alpha=0.3, label="Price")
    ax_rsi = axes[1].twinx()
    ax_rsi.plot(df.index[-EDA_RECENT_DAYS:], df["RSI_14"].tail(EDA_RECENT_DAYS), color="purple", label="RSI")
    ax_rsi.axhline(70, color="red", linestyle="--")
    ax_rsi.axhline(30, color="green", linestyle="--")
    axes[1].set_title("RSI (Momentum) vs Price")

    plt.tight_layout()
    path = output_dir / f"{ticker}_eda.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path
