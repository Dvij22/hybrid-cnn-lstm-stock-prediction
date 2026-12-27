"""SHAP and single-prediction explanations for the CNN-LSTM model."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.preprocess import invert_close


def shap_sample_sizes(
    n_train: int,
    n_test: int,
    n_background: int = 80,
    n_explain: int = 60,
) -> tuple[int, int]:
    """Cap SHAP background/explain counts to the available train and test rows."""
    if n_train < 1 or n_test < 1:
        raise ValueError("SHAP needs at least one training window and one test window.")
    return min(n_background, n_train), min(n_explain, n_test)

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
        self._shap_values = None
        self._shap_importance = None
        self._single_cache = {}

    def _pred_fn(self, X):
        X3 = X.reshape(-1, self.window, self.n_features)
        return self.model.predict(X3, verbose=0).flatten()

    def compute_shap_importance(self, n_background=80, n_explain=60) -> list[dict]:
        """Global feature importance via SHAP KernelExplainer."""
        if self._shap_importance is not None:
            return self._shap_importance

        n_background, n_explain = shap_sample_sizes(
            len(self.X_train), len(self.X_test), n_background, n_explain
        )
        bg = self.X_train[:n_background].reshape(n_background, -1)
        expl = self.X_test[:n_explain].reshape(n_explain, -1)

        explainer = shap.KernelExplainer(self._pred_fn, bg)
        shap_values = explainer.shap_values(expl, nsamples=100)
        sv = shap_values.reshape(n_explain, self.window, self.n_features)
        mean_abs = np.abs(sv).mean(axis=(0, 1))
        order = np.argsort(mean_abs)[::-1]
        self._shap_values = sv
        self._shap_importance = [
            {"feature": self.feature_cols[i], "importance": round(float(mean_abs[i]), 6)}
            for i in order
        ]
        return self._shap_importance

    def shap_feature_importance(self, output_dir: Path, show: bool = True, n_background=80, n_explain=60):
        """Global feature importance via SHAP KernelExplainer."""
        importance = self.compute_shap_importance(n_background=n_background, n_explain=n_explain)
        mean_abs = {item["feature"]: item["importance"] for item in importance}

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle(
            f"{self.ticker}  ·  SHAP Feature Importance",
            fontsize=14,
            fontweight="bold",
            color=PAL["text"],
        )

        ordered_features = [item["feature"] for item in importance]
        colors = plt.cm.plasma(np.linspace(0.2, 0.85, self.n_features))
        ax.barh(
            ordered_features[::-1],
            [mean_abs[name] for name in ordered_features[::-1]],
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
        return self._shap_values

    def compute_single_prediction(self, day_index: int = 0, date: str | None = None) -> dict:
        """Return numbers for one test-day explanation."""
        day_index = int(np.clip(day_index, 0, len(self.X_test) - 1))
        cached = self._single_cache.get(day_index)
        if cached is not None:
            result = dict(cached)
            result["date"] = date
            return result
        X_single = self.X_test[[day_index]]

        mc_preds = np.array(
            [self.model(X_single, training=True).numpy().flatten()[0] for _ in range(200)]
        )
        mc_inv = invert_close(mc_preds, self.scaler, self.feature_cols, self.target_idx)
        pred_mean = float(mc_inv.mean())
        pred_std = float(mc_inv.std())
        pred_lo = float(np.percentile(mc_inv, 5))
        pred_hi = float(np.percentile(mc_inv, 95))
        actual = float(self.y_true[day_index])

        base_pred = self.model.predict(X_single, verbose=0).flatten()[0]
        impacts = []
        for fi in range(self.n_features):
            altered = X_single.copy()
            altered[:, :, fi] = 0
            impacts.append(base_pred - self.model.predict(altered, verbose=0).flatten()[0])
        impacts = np.array(impacts)
        order = np.argsort(np.abs(impacts))[::-1]

        top_up = top_down = "—"
        for i in order:
            if impacts[i] > 0 and top_up == "—":
                top_up = self.feature_cols[i]
            if impacts[i] < 0 and top_down == "—":
                top_down = self.feature_cols[i]
        direction = "UP" if pred_mean > actual else "DOWN"
        conf_label = "high" if pred_std > 5 else "moderate" if pred_std > 2 else "low"
        narrative = (
            f"The model predicted {direction} versus the actual close of ${actual:.2f}, "
            f"with {top_up} as the strongest upward driver. "
            f"{conf_label.capitalize()} uncertainty: ±${pred_std:.2f}."
        )
        result = {
            "day_index": day_index,
            "date": date,
            "predicted": round(pred_mean, 2),
            "actual": round(actual, 2),
            "error": round(abs(pred_mean - actual), 2),
            "std": round(pred_std, 2),
            "low": round(pred_lo, 2),
            "high": round(pred_hi, 2),
            "direction_vs_actual": direction,
            "confidence": conf_label,
            "top_up": top_up,
            "top_down": top_down,
            "narrative": narrative,
            "impacts": [
                {"feature": self.feature_cols[i], "impact": round(float(impacts[i]), 6)}
                for i in order
            ],
            "mc_samples": [round(float(value), 2) for value in mc_inv],
        }
        self._single_cache[day_index] = dict(result)
        return result

    def explain_single_prediction(self, output_dir: Path, day_index: int = 0, show: bool = True, date: str | None = None):
        """Panel for one prediction: feature impact, uncertainty, and a short summary."""
        explanation = self.compute_single_prediction(day_index=day_index, date=date)
        impacts = {item["feature"]: item["impact"] for item in explanation["impacts"]}
        ordered = [item["feature"] for item in explanation["impacts"]]
        pred_mean = explanation["predicted"]
        pred_std = explanation["std"]
        pred_lo = explanation["low"]
        pred_hi = explanation["high"]
        actual = explanation["actual"]
        mc_inv = np.array(explanation["mc_samples"])

        fig = plt.figure(figsize=(18, 11))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)
        fig.suptitle(
            f"{self.ticker}  ·  Single Prediction Explainer  [Test Day {explanation['day_index']}]",
            fontsize=14,
            fontweight="bold",
            color=PAL["text"],
        )

        ax_a = fig.add_subplot(gs[0, :2])
        ax_a.barh(ordered[::-1], [impacts[name] for name in ordered[::-1]])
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
        narrative = (
            f"PREDICTION SUMMARY\n{'─' * 30}\n"
            f"Predicted : ${pred_mean:>8.2f}\n"
            f"Actual    : ${actual:>8.2f}\n"
            f"Error     : ${explanation['error']:>8.2f}\n"
            f"Confidence: ±${pred_std:.2f} (1σ)\n"
            f"90% Range : ${pred_lo:.1f} – ${pred_hi:.1f}\n\n"
            f"KEY DRIVERS\n{'─' * 30}\n"
            f"Bullish : {explanation['top_up']}\nBearish : {explanation['top_down']}\n\n"
            f"NARRATIVE\n{'─' * 30}\n"
            f"Model predicted {explanation['direction_vs_actual']}\n"
            f"driven by {explanation['top_up']}.\n"
            f"{explanation['confidence'].capitalize()} uncertainty."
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
