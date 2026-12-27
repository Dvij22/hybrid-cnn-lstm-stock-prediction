# Architecture

Local research tool: next-day return forecasting with simple baselines first, then a hybrid CNN-LSTM only when walk-forward skill supports it. FastAPI serves cached forecasts and an explicit retrain job. A React dashboard is unchanged in this phase. Not investment advice.

## Folder map

```text
api.py                 FastAPI dashboard API and optional static frontend
main.py                CLI entry: train by default, `--forecast` loads cache
config.py              Tickers, window, training, paths, API host/port, Ollama
requirements.txt       Python deps (numpy, pandas, yfinance, tensorflow, fastapi, …)
src/
  data.py              Yahoo OHLCV download
  features.py          Decision-time return/volatility features; price reconstruction
  calendar.py          Holiday-aware US and India trading sessions
  preprocess.py        Train-only MinMax scale of features, embargoed windows, return target
  baselines.py         Persistence, drift, Ridge, GBDT, walk-forward folds, champion pick
  model.py             Conv1D → LSTM → LSTM → Dense(1) return model
  pipeline.py          Walk-forward, champion fit, cache, forecast orchestration
  registry.py          models/{TICKER}/ model + scaler + metadata
  evaluate.py          Price metrics after reconstruction, persistence/drift skill
  uncertainty.py       Residual/conformal bands that widen with horizon
  explain.py           Optional SHAP + residual-band single-day panel
  plots.py             EDA correlation + RSI payload/charts
  sentiment.py         Cached forecast bands; VADER/Ollama news sidecar
  market.py            Cached India index/stock board
frontend/              React 18 + Vite + Recharts dashboard
  src/App.jsx          UI, job polling, charts
  src/api.js           /api fetch helpers
  vite.config.js       Dev server 5173, /api proxy → 127.0.0.1:8000
tests/                 Offline pytest (no Yahoo, no TF training)
models/                {TICKER}/metadata.json, scaler, residuals, champion artifact
outputs/               Charts, {TICKER}_metrics.json, latest metrics.json, jobs/{id}.json
```

There is no database. Job status is persisted under `outputs/jobs/`. Forecasts load cached models instead of retraining.

## Tech stack

| Layer | Stack |
|---|---|
| ML | TensorFlow/Keras, scikit-learn (MinMaxScaler, Ridge, HistGradientBoostingRegressor), pandas, pandas_ta, numpy, joblib |
| Data | yfinance, Google News RSS, optional local Ollama (`phi3`) |
| XAI | SHAP KernelExplainer on the CLI path only, matplotlib, seaborn |
| API | FastAPI, Pydantic, uvicorn |
| UI | React 18, Vite 5, Recharts |
| Tests | pytest (offline unit tests) |

Python 3.10+ (current machine: 3.13). Node 20. No linter or type-checker is configured.

## Key data flows

1. **CLI train:** `python main.py` → `run_pipeline` → download → return features → walk-forward → champion fit → cache → forecast bands → `models/{TICKER}/` + `outputs/`.
2. **CLI forecast:** `python main.py --forecast` → `run_forecast` → load cache → latest window → bands. No retrain.
3. **Dashboard train:** UI `startJob(ticker)` → `POST /api/jobs` → background thread → `run_pipeline` with SHAP skipped → UI polls `GET /api/jobs/{id}`.
4. **Dashboard forecast:** `POST /api/forecast` → `run_forecast` → cached champion. Missing cache is 404.
5. **India board:** `GET /api/market/india` → `src/market.py` (60s cache) → NIFTY/SENSEX and NSE names.
6. **News sidecar:** Yahoo headlines + Google RSS → VADER scores → optional Ollama context. Failures degrade; the price forecast still returns. News is never a second price forecast.
7. **Forecast path:** last 30-day return window → champion log return → `prev_close * exp(return)` → residual band. Later days rebuild close-only features and widen the band with `sqrt(horizon)`.

Training is an explicit job for the requested ticker. One API training job may run at a time. Interactive API runs skip heavy SHAP.

## Naming and contracts

- Python modules/functions: `snake_case`. Constants: `UPPER_SNAKE` in `config.py`.
- Tickers: Yahoo symbols, uppercased (`AAPL`, `RELIANCE.NS`). Artifact folder is `models/{TICKER}/`.
- Features (`FEATURE_COLS`): Log_Return, Lag_Return_1..3, Realized_Vol_10, RSI_14, Volume_Z_20. Raw OHLCV stay on the frame for charts only.
- Target: next-day **log return**. Chart prices are reconstructed from the previous close. Window size 30. Reserve a chronological 70/15/15 train/val/test split first, then drop a 30-sample embargo at both cuts. Each split keeps at least one sample. Feature scaler fits on the training period only. The target itself is left unscaled.
- Walk-forward compares Persistence, Drift, Ridge, GBDT, and CNN-LSTM on samples strictly before the holdout test cut. The champion is the lowest walk-forward MAE; a learned model is promoted only when it beats persistence. CNN-LSTM is not forced to win. The holdout test set is scored once after the champion is fit on train.
- Registry metadata stores seed, data cutoff, feature hash, champion, training-period drift mean, holdout metrics, and walk-forward metrics versus baselines. Cached drift forecasts reuse that stored mean.
- Residual bands are calibrated on the unused post-train embargo slice, not on the CNN early-stopping validation set.
- Training periods are `2y`, `5y`, `10y`, and `max`. Shorter Yahoo windows are rejected because they cannot support the embargoed split.
- Directional accuracy compares predicted and actual closes with the previous close. Flat moves (`close == prev_close`) are their own class. Persistence and drift remain first-class baselines; skill is `1 - MAE_model / MAE_baseline`.
- Uncertainty uses residual/conformal bands, not Monte Carlo dropout. Multi-day bands widen with horizon. Forecast bars are not fake OHLC candles.
- Trading calendars skip weekends and a fixed holiday set: NYSE for default tickers, simple NSE dates for `.NS`/`.BO`.
- Narratives use `$` or `₹` from the ticker.
- API routes under `/api`: `/health`, `/tickers`, `/news/{ticker}`, `/market/india`, `/jobs`, `/jobs/{job_id}`, `/forecast`.
- Pipeline JSON used by the UI: `metrics`, `loss`, `past`, `eda`, `shap`, `single_day`, `forecast`, `disclaimer`. Forecast rows keep `price` and add `low`/`high` bands. `forecast.agreement` is `sidecar`.
- React: function components; HTTP only in `frontend/src/api.js`; styles in `frontend/src/App.css`. Phase 3 owns UI updates for cache-first forecast.
- Tests insert the repo root on `sys.path` and avoid network/TensorFlow training.

## Agent boundaries

- Backend: `api.py`, `main.py`
- Frontend: `frontend/src/**`, Vite config
- ML/data: `src/**`, `config.py`
- Tests: `tests/**`
- Plan with `@01-orchestrator`; review with `@06-code-reviewer`. Rules live in `.cursor/rules/`.
