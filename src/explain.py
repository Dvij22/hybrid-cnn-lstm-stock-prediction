"""SHAP and single-prediction explanations for the CNN-LSTM model."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.preprocess import invert_close

PAL = {
    "bg": "#0F1117",
    "panel": "#1A1D27",
    "accent1": "#2BCBBA",
    "accent2": "#F7B731",
    "accent3": "#FF6B6B",
    "accent4": "#4D96FF",
    "accent5": "#A29BFE",
    "text": "#E8EAF0",
    "subtext": "#8B8FA8",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAL["bg"],
            "axes.facecolor": PAL["panel"],
            "axes.edgecolor": PAL["subtext"],
            "axes.labelcolor": PAL["text"],
            "xtick.color": PAL["subtext"],
            "ytick.color": PAL["subtext"],
            "text.color": PAL["text"],
            "grid.color": "#2A2D3A",
            "grid.linestyle": "--",
            "grid.alpha": 0.5,
            "legend.facecolor": PAL["panel"],
            "legend.edgecolor": PAL["subtext"],
            "font.family": "monospace",
        }
    )


class StockXAI:
    """Explain CNN-LSTM predictions with SHAP and a single-day panel."""

    def __init__(self, model, X_train, X_test, y_test, scaler, feature_cols, target_idx, ticker="STOCK"):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_test = y_test
        self.scaler = scaler
        self.feature_cols = feature_cols
        self.target_idx = target_idx
        self.ticker = ticker
        self.n_features = len(feature_cols)
        self.window = X_test.shape[1]
        _style()
        self.y_pred_scaled = model.predict(X_test, verbose=0).flatten()
        self.y_pred = invert_close(self.y_pred_scaled, scaler, feature_cols, target_idx)
        self.y_true = invert_close(y_test, scaler, feature_cols, target_idx)

    def _pred_fn(self, X):
        X3 = X.reshape(-1, self.window, self.n_features)
        return self.model.predict(X3, verbose=0).flatten()

    def shap_feature_importance(self, output_dir: Path, show: bool = True, n_background=80, n_explain=60):
        """Global feature importance via SHAP KernelExplainer."""
        bg = self.X_train[:n_background].reshape(n_background, -1)
        expl = self.X_test[:n_explain].reshape(n_explain, -1)

        explainer = shap.KernelExplainer(self._pred_fn, bg)
        shap_values = explainer.shap_values(expl, nsamples=100)
        sv = shap_values.reshape(n_explain, self.window, self.n_features)
        mean_abs = np.abs(sv).mean(axis=(0, 1))

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle(
            f"{self.ticker}  ·  SHAP Feature Importance",
            fontsize=14,
            fontweight="bold",
            color=PAL["text"],
        )

        order = np.argsort(mean_abs)[::-1]
        colors = plt.cm.plasma(np.linspace(0.2, 0.85, self.n_features))
        ax.barh(
            [self.feature_cols[i] for i in order[::-1]],
            mean_abs[order[::-1]],
            color=colors[::-1],
        )
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Global Feature Importance", fontweight="bold")
        ax.grid(axis="x")
        plt.tight_layout()

        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{self.ticker}_shap.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

        self._shap_values = sv
        return sv

    def explain_single_prediction(self, output_dir: Path, day_index: int = 0, show: bool = True):
        """Panel for one prediction: feature impact, uncertainty, and a short summary."""
        X_single = self.X_test[[day_index]]

        mc_preds = np.array(
            [self.model(X_single, training=True).numpy().flatten()[0] for _ in range(200)]
        )
        mc_inv = invert_close(mc_preds, self.scaler, self.feature_cols, self.target_idx)
        pred_mean = mc_inv.mean()
        pred_std = mc_inv.std()
        pred_lo = np.percentile(mc_inv, 5)
        pred_hi = np.percentile(mc_inv, 95)
        actual = self.y_true[day_index]

        base_pred = self.model.predict(X_single, verbose=0).flatten()[0]
        impacts = []
        for fi in range(self.n_features):
            altered = X_single.copy()
            altered[:, :, fi] = 0
            impacts.append(base_pred - self.model.predict(altered, verbose=0).flatten()[0])
        impacts = np.array(impacts)

        fig = plt.figure(figsize=(18, 11))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)
        fig.suptitle(
            f"{self.ticker}  ·  Single Prediction Explainer  [Test Day {day_index}]",
            fontsize=14,
            fontweight="bold",
            color=PAL["text"],
        )

        ax_a = fig.add_subplot(gs[0, :2])
        order = np.argsort(np.abs(impacts))[::-1]
        imp_ord = impacts[order]
        ax_a.barh([self.feature_cols[i] for i in order[::-1]], imp_ord[::-1])
        ax_a.axvline(0, color=PAL["subtext"], linewidth=1)
        ax_a.set_title("Feature Impact\n(+ve = pushes price UP  |  -ve = pushes price DOWN)", fontweight="bold")
        ax_a.set_xlabel("Change in predicted price (scaled)")
        ax_a.grid(axis="x")

        ax_b = fig.add_subplot(gs[0, 2])
        ax_b.hist(mc_inv, bins=30, color=PAL["accent4"], alpha=0.75, edgecolor="none")
        ax_b.axvline(pred_mean, color=PAL["accent2"], linewidth=2, label=f"Mean ${pred_mean:.2f}")
        ax_b.axvline(actual, color=PAL["accent1"], linewidth=2, linestyle="--", label=f"Actual ${actual:.2f}")
        ax_b.axvspan(pred_lo, pred_hi, alpha=0.2, color=PAL["accent5"], label=f"90% CI [{pred_lo:.1f}, {pred_hi:.1f}]")
        ax_b.set_title("MC-Dropout Uncertainty", fontweight="bold")
        ax_b.set_xlabel("Predicted Price ($)")
        ax_b.set_ylabel("Frequency")
        ax_b.legend(fontsize=8)
        ax_b.grid()

        ax_d = fig.add_subplot(gs[1, :])
        ax_d.axis("off")
        top_up = top_down = "—"
        for i in order:
            if impacts[i] > 0 and top_up == "—":
                top_up = self.feature_cols[i]
            if impacts[i] < 0 and top_down == "—":
                top_down = self.feature_cols[i]
        direction = "UP" if pred_mean > actual else "DOWN"
        conf_label = "high" if pred_std > 5 else "moderate" if pred_std > 2 else "low"
        narrative = (
            f"PREDICTION SUMMARY\n{'─' * 30}\n"
            f"Predicted : ${pred_mean:>8.2f}\n"
            f"Actual    : ${actual:>8.2f}\n"
            f"Error     : ${abs(pred_mean - actual):>8.2f}\n"
            f"Confidence: ±${pred_std:.2f} (1σ)\n"
            f"90% Range : ${pred_lo:.1f} – ${pred_hi:.1f}\n\n"
            f"KEY DRIVERS\n{'─' * 30}\n"
            f"Bullish : {top_up}\nBearish : {top_down}\n\n"
            f"NARRATIVE\n{'─' * 30}\n"
            f"Model predicted {direction}\n"
            f"driven by {top_up}.\n"
            f"{conf_label.capitalize()} uncertainty."
        )
        ax_d.text(
            0.05,
            0.95,
            narrative,
            transform=ax_d.transAxes,
            fontsize=9,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor=PAL["panel"], edgecolor=PAL["accent1"], linewidth=1.5),
            color=PAL["text"],
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{self.ticker}_single_prediction.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return path
