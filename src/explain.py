"""SHAP and single-prediction explanations. Heavy SHAP stays off the API hot path."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.features import currency_symbol, reconstruct_closes
from src.uncertainty import conformal_quantile, return_band


def confidence_from_band(pred_price, low, high) -> str:
    """Label residual-band uncertainty from the band width as a percent of price."""
    span_pct = 100.0 * (float(high) - float(low)) / max(abs(float(pred_price)), 1e-9)
    if span_pct > 5:
        return "high"
    if span_pct > 2:
        return "moderate"
    return "low"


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


def _predict_returns(model, windows: np.ndarray, champion: str) -> np.ndarray:
    if champion in {"ridge", "gbdt"}:
        from src.baselines import predict_sklearn_returns

        return predict_sklearn_returns(model, windows)
    return np.asarray(model.predict(windows, verbose=0), dtype=float).reshape(-1)


class StockXAI:
    """Explain champion predictions with optional SHAP and a residual band."""

    def __init__(
        self,
        model,
        X_train,
        X_test,
        y_test,
        prev_close,
        residuals,
        ticker="STOCK",
        champion: str = "cnn_lstm",
        feature_cols=None,
    ):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_test = np.asarray(y_test, dtype=float)
        self.prev_close = np.asarray(prev_close, dtype=float)
        self.residuals = np.asarray(residuals, dtype=float)
        self.ticker = ticker
        self.champion = champion
        self.feature_cols = list(feature_cols or [])
        self.n_features = self.X_test.shape[2]
        self.window = X_test.shape[1]
        self.currency = currency_symbol(ticker)
        _style()
        self.y_pred_ret = _predict_returns(model, X_test, champion)
        self.y_pred = reconstruct_closes(self.prev_close, self.y_pred_ret)
        self.y_true = reconstruct_closes(self.prev_close, self.y_test)
        self.band_width = conformal_quantile(self.residuals)
        self._shap_values = None
        self._shap_importance = None
        self._single_cache = {}

    def _pred_fn(self, X):
        X3 = X.reshape(-1, self.window, self.n_features)
        return _predict_returns(self.model, X3, self.champion)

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
        names = self.feature_cols or [f"f{i}" for i in range(self.n_features)]
        self._shap_values = sv
        self._shap_importance = [
            {"feature": names[i], "importance": round(float(mean_abs[i]), 6)}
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
        colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(ordered_features)))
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
        """Return numbers for one test-day explanation using residual bands."""
        day_index = int(np.clip(day_index, 0, len(self.X_test) - 1))
        cached = self._single_cache.get(day_index)
        if cached is not None:
            result = dict(cached)
            result["date"] = date
            return result
        X_single = self.X_test[[day_index]]
        predicted_return = float(_predict_returns(self.model, X_single, self.champion)[0])
        band = return_band(self.prev_close[day_index], predicted_return, self.band_width)
        pred_mean = band["price"]
        pred_lo = band["low"]
        pred_hi = band["high"]
        pred_std = float(np.std(self.residuals)) if len(self.residuals) else 0.0
        actual = float(self.y_true[day_index])
        names = self.feature_cols or [f"f{i}" for i in range(self.n_features)]

        base_pred = predicted_return
        impacts = []
        for fi in range(self.n_features):
            altered = X_single.copy()
            altered[:, :, fi] = 0
            impacts.append(base_pred - float(_predict_returns(self.model, altered, self.champion)[0]))
        impacts = np.array(impacts)
        order = np.argsort(np.abs(impacts))[::-1]

        top_up = top_down = "—"
        for i in order:
            if impacts[i] > 0 and top_up == "—":
                top_up = names[i]
            if impacts[i] < 0 and top_down == "—":
                top_down = names[i]
        direction = "UP" if pred_mean > actual else "DOWN"
        conf_label = confidence_from_band(pred_mean, pred_lo, pred_hi)
        narrative = (
            f"The model predicted {direction} versus the actual close of {self.currency}{actual:.2f}, "
            f"with {top_up} as the strongest upward driver. "
            f"{conf_label.capitalize()} residual band: {self.currency}{pred_lo:.2f}–{self.currency}{pred_hi:.2f}."
        )
        result = {
            "day_index": day_index,
            "date": date,
            "predicted": round(pred_mean, 2),
            "actual": round(actual, 2),
            "error": round(abs(pred_mean - actual), 2),
            "std": round(pred_std, 4),
            "low": round(pred_lo, 2),
            "high": round(pred_hi, 2),
            "direction_vs_actual": direction,
            "confidence": conf_label,
            "top_up": top_up,
            "top_down": top_down,
            "narrative": narrative,
            "impacts": [
                {"feature": names[i], "impact": round(float(impacts[i]), 6)}
                for i in order
            ],
            "mc_samples": [],
        }
        self._single_cache[day_index] = dict(result)
        return result

    def explain_single_prediction(self, output_dir: Path, day_index: int = 0, show: bool = True, date: str | None = None):
        """Panel for one prediction: feature impact, residual band, and a short summary."""
        explanation = self.compute_single_prediction(day_index=day_index, date=date)
        impacts = {item["feature"]: item["impact"] for item in explanation["impacts"]}
        ordered = [item["feature"] for item in explanation["impacts"]]
        pred_mean = explanation["predicted"]
        pred_std = explanation["std"]
        pred_lo = explanation["low"]
        pred_hi = explanation["high"]
        actual = explanation["actual"]
        residual_prices = reconstruct_closes(
            np.full(len(self.residuals), self.prev_close[explanation["day_index"]]),
            self.y_pred_ret[explanation["day_index"]] + self.residuals,
        )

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
        ax_a.set_title("Feature Impact\n(+ve = pushes return UP  |  -ve = pushes return DOWN)", fontweight="bold")
        ax_a.set_xlabel("Change in predicted log return")
        ax_a.grid(axis="x")

        ax_b = fig.add_subplot(gs[0, 2])
        ax_b.hist(residual_prices, bins=min(30, max(len(residual_prices), 1)), color=PAL["accent4"], alpha=0.75, edgecolor="none")
        ax_b.axvline(pred_mean, color=PAL["accent2"], linewidth=2, label=f"Forecast {self.currency}{pred_mean:.2f}")
        ax_b.axvline(actual, color=PAL["accent1"], linewidth=2, linestyle="--", label=f"Actual {self.currency}{actual:.2f}")
        ax_b.axvspan(pred_lo, pred_hi, alpha=0.2, color=PAL["accent5"], label=f"Band [{pred_lo:.1f}, {pred_hi:.1f}]")
        ax_b.set_title("Residual / Conformal Band", fontweight="bold")
        ax_b.set_xlabel(f"Price ({self.currency})")
        ax_b.set_ylabel("Frequency")
        ax_b.legend(fontsize=8)
        ax_b.grid()

        ax_d = fig.add_subplot(gs[1, :])
        ax_d.axis("off")
        narrative = (
            f"PREDICTION SUMMARY\n{'─' * 30}\n"
            f"Predicted : {self.currency}{pred_mean:>8.2f}\n"
            f"Actual    : {self.currency}{actual:>8.2f}\n"
            f"Error     : {self.currency}{explanation['error']:>8.2f}\n"
            f"Residual σ: {pred_std:.4f}\n"
            f"Band      : {self.currency}{pred_lo:.1f} – {self.currency}{pred_hi:.1f}\n\n"
            f"KEY DRIVERS\n{'─' * 30}\n"
            f"Bullish : {explanation['top_up']}\nBearish : {explanation['top_down']}\n\n"
            f"NARRATIVE\n{'─' * 30}\n"
            f"Model predicted {explanation['direction_vs_actual']}\n"
            f"driven by {explanation['top_up']}.\n"
            f"{explanation['confidence'].capitalize()} residual uncertainty."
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
