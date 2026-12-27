# Hybrid CNN-LSTM Stock Price Prediction

A course project that predicts the next trading day’s closing price with a hybrid **CNN-LSTM** model. The CNN layer looks for short local patterns. The LSTM layers remember the recent price sequence. The default example uses about five years of daily **AAPL** data from Yahoo Finance.

This repository is the cleaned, multi-file version of the original single notebook.

**This is a learning project, not investment advice.** It does not tell you what to buy or sell.

## What the model does

1. Downloads daily open, high, low, close, and volume.
2. Adds simple features: log return, RSI, ATR, and lagged returns.
3. Builds 30-day windows and predicts the next close.
4. Reports how close the predicted prices were.
5. Optionally explains one prediction and reads recent headlines.

## Project layout

```text
hybrid-cnn-lstm-stock-prediction/
├── main.py                 # Run the full pipeline
├── config.py               # Ticker, window size, training settings
├── requirements.txt
├── src/
│   ├── data.py             # Download prices and build features
│   ├── preprocess.py       # Scale data and make 30-day windows
│   ├── model.py            # CNN-LSTM architecture
│   ├── plots.py            # Correlation and RSI charts
│   ├── evaluate.py         # Test metrics and prediction chart
│   ├── explain.py          # SHAP and single-prediction explanation
│   └── sentiment.py        # Next-day forecast + news sentiment
├── outputs/                # Saved charts
└── models/                 # Saved trained model
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

News commentary is optional. If you want the Ollama verdict:

```bash
ollama pull phi3
ollama serve
```

If Ollama is not running, the script still finishes and marks the news verdict as uncertain.

## How to run

Full run, including charts, explanation, and news:

```bash
python main.py
```

A quieter run that only trains and scores the model:

```bash
python main.py --ticker AAPL --skip-eda --skip-xai --skip-sentiment --no-show
```

Change the stock with `--ticker`, for example `--ticker MSFT`.

## Frontend

The dashboard lets you pick a ticker, retrain from scratch, and view the same metrics, charts, SHAP explanation, 7-day forecast, and news commentary in the browser.

Install the React app once:

```bash
cd frontend
npm install
```

Start the API from the project root:

```bash
python api.py
```

In a second terminal, start the webpage:

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Each ticker change trains a new model, so a run can take a few minutes.

## Results

The charts below are saved artifacts from an earlier AAPL run. They are illustrations, not a current scorecard. Re-running `python main.py` refreshes the files in `outputs/`. Read R² together with directional accuracy and skill versus the persistence baseline. Price-level R² can look strong even when the model does not beat “tomorrow equals today.”

### Data check

The left chart shows how the input features move together. The right chart shows recent AAPL price against RSI.

![AAPL feature correlation and RSI](outputs/AAPL_eda.png)

### Predicted vs actual price

The model tracks the overall AAPL path on the test days. The loss chart shows training settling while validation loss stays higher.

![AAPL predicted vs actual price and training loss](outputs/AAPL_prediction.png)

### Which features mattered

SHAP ranks the inputs by how much they moved the prediction. Recent price fields such as Open, Low, Close, and High are the strongest.

![AAPL SHAP feature importance](outputs/AAPL_shap.png)

### One test-day explanation

This panel explains test day 19: feature impact, a range of possible prices, and a short summary.

![AAPL single prediction explanation](outputs/AAPL_single_prediction.png)

## What you will see

The test report prints:

- **R²**: how closely predicted prices follow the actual price path. Closer to 1 is a tighter fit.
- **MAPE**: average miss as a percent of the actual price.
- **Average price error**: average miss in the ticker’s currency, which is easier to read than MAPE.
- **Directional accuracy**: how often the predicted close and the actual close moved the same way versus the previous close. A flat close (`close == previous close`) counts as its own class. Near 50% is close to guessing.
- **Persistence / drift MAE** and **skill vs persistence**: whether the model beat a naive “tomorrow equals today” forecast. Positive skill means lower error than that baseline.

Charts are written to `outputs/`. The trained model is written to `models/`. Scores are saved in `outputs/{TICKER}_metrics.json` and copied to `outputs/metrics.json` for the latest run.

## Notes on the original results

The course report described the hybrid model on AAPL with an R² near 0.83 and a MAPE near 3.52%. Exact numbers change if Yahoo Finance history, the run date, or the random seed changes. Price-level scores can look strong even when up/down calls stay close to a coin flip, because tomorrow’s close is often near today’s close.
