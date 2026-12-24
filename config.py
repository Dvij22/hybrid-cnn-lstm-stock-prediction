"""Project settings for the hybrid CNN-LSTM stock forecaster."""

TICKER = "AAPL"
PERIOD = "5y"
WINDOW_SIZE = 30
TRAIN_FRACTION = 0.80

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 10

CONV_FILTERS = 64
CONV_KERNEL_SIZE = 3
LSTM_UNITS = 64
DROPOUT_RATE = 0.2

N_FORECAST_DAYS = 7
TOP_NEWS = 5
OLLAMA_MODEL = "phi3"
OLLAMA_URL = "http://localhost:11434/api/generate"

FEATURE_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Log_Return",
    "RSI_14",
    "ATR_14",
    "Lag_Return_1",
    "Lag_Return_2",
    "Lag_Return_3",
]

OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

API_HOST = "127.0.0.1"
API_PORT = 8000
