# Architecture

Learning project: next-day close prediction with a hybrid CNN-LSTM, plus a local dashboard. Not investment advice.

## Folder map

```text
api.py                 FastAPI dashboard API and optional static frontend
main.py                CLI entry: argparse → run_pipeline
config.py              Tickers, window, training, paths, API host/port, Ollama
requirements.txt       Python deps (numpy, pandas, yfinance, tensorflow, fastapi, …)
src/
  data.py              Yahoo OHLCV download + RSI/ATR/lag features
  preprocess.py        Train-only MinMax scale, embargoed train/val/test windows, invert_close
  model.py             Conv1D → LSTM → LSTM → Dense(1)
  pipeline.py          Train/eval/XAI/forecast orchestration
  evaluate.py          Price metrics, direction vs previous close, persistence/drift skill
  explain.py           SHAP importance + single-day MC dropout panel
  plots.py             EDA correlation + RSI payload/charts
  sentiment.py         7-day forecast, Yahoo/Google news, VADER, Ollama
  market.py            Cached India index/stock board
frontend/              React 18 + Vite + Recharts dashboard
  src/App.jsx          UI, job polling, charts
  src/api.js           /api fetch helpers
  vite.config.js       Dev server 5173, /api proxy → 127.0.0.1:8000
tests/                 Offline pytest (no Yahoo, no TF training)
models/                {TICKER}_cnn_lstm.keras
outputs/               Charts, {TICKER}_metrics.json, and latest metrics.json
```

There is no database. Jobs live in process memory. Artifacts are files on disk.

## Tech stack

| Layer | Stack |
|---|---|
| ML | TensorFlow/Keras, scikit-learn MinMaxScaler, pandas, pandas_ta, numpy |
| Data | yfinance, Google News RSS, optional local Ollama (`phi3`) |
| XAI | SHAP KernelExplainer, matplotlib, seaborn |
| API | FastAPI, Pydantic, uvicorn |
| UI | React 18, Vite 5, Recharts |
| Tests | pytest (offline unit tests) |

Python 3.10+ (current machine: 3.13). Node 20. No linter or type-checker is configured.

## Key data flows

1. **CLI:** `python main.py` → `run_pipeline` → download → features → windows → train → evaluate/XAI/news → `models/` + `outputs/`.
2. **Dashboard:** UI `startJob(ticker)` → `POST /api/jobs` → background thread → same `run_pipeline` → UI polls `GET /api/jobs/{id}` every 1s.
3. **India board:** `GET /api/market/india` → `src/market.py` (60s cache) → NIFTY/SENSEX and NSE names.
4. **News:** Yahoo headlines + Google RSS → VADER scores → optional Ollama UP/DOWN/UNCERTAIN. Failures degrade; the price forecast still returns.
5. **Forecast:** last 30-day window → predicted close → synthetic OHLCV bar → rebuild features → next day (7 trading days).

Training is always fresh for the requested ticker. One API job may run at a time.

## Naming and contracts

- Python modules/functions: `snake_case`. Constants: `UPPER_SNAKE` in `config.py`.
- Tickers: Yahoo symbols, uppercased (`AAPL`, `RELIANCE.NS`). Artifact prefix is the ticker.
- Features (`FEATURE_COLS`): Open, High, Low, Close, Volume, Log_Return, RSI_14, ATR_14, Lag_Return_1..3.
- Target: next-day **Close**, inverse-scaled to price. Window size 30. Reserve a chronological 70/15/15 train/val/test split first, then drop a 30-sample embargo at both cuts. Each split keeps at least one sample. Scaler fits on the training period only. Early stopping uses validation, not test.
- Training periods are `2y`, `5y`, `10y`, and `max`. Shorter Yahoo windows are rejected because they cannot support the embargoed split.
- Directional accuracy compares predicted and actual closes with the previous close. Flat moves (`close == prev_close`) are their own class. Persistence and drift are reported as baselines; skill is `1 - MAE_model / MAE_baseline`.
- API routes under `/api`: `/health`, `/tickers`, `/news/{ticker}`, `/market/india`, `/jobs`, `/jobs/{job_id}`.
- Pipeline JSON used by the UI: `metrics`, `loss`, `past`, `eda`, `shap`, `single_day`, `forecast`, `disclaimer`.
- React: function components; HTTP only in `frontend/src/api.js`; styles in `frontend/src/App.css`.
- Tests insert the repo root on `sys.path` and avoid network/TensorFlow.

## Agent boundaries

- Backend: `api.py`, `main.py`
- Frontend: `frontend/src/**`, Vite config
- ML/data: `src/**`, `config.py`
- Tests: `tests/**`
- Plan with `@01-orchestrator`; review with `@06-code-reviewer`. Rules live in `.cursor/rules/`.
