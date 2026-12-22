"""Exploratory charts for price, RSI, and feature correlation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def perform_eda(df: pd.DataFrame, ticker: str, output_dir: Path, show: bool = True) -> Path:
    """Save a correlation heatmap and a recent price/RSI chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(22, 6))

    cols_for_corr = ["Close", "Volume", "Log_Return", "RSI_14", "ATR_14"]
    sns.heatmap(df[cols_for_corr].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=axes[0])
    axes[0].set_title("Feature Correlation Heatmap")

    axes[1].plot(df.index[-200:], df["Close"].tail(200), color="black", alpha=0.3, label="Price")
    ax_rsi = axes[1].twinx()
    ax_rsi.plot(df.index[-200:], df["RSI_14"].tail(200), color="purple", label="RSI")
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
