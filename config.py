"""Project settings for the hybrid CNN-LSTM stock forecaster."""

TICKER = "AAPL"
PERIOD = "5y"
WINDOW_SIZE = 30
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
SPLIT_EMBARGO = WINDOW_SIZE
RANDOM_SEED = 42
# Short Yahoo windows cannot support a 30-day window, 70/15/15 split, and 30-sample embargo.
ALLOWED_PERIODS = ("2y", "5y", "10y", "max")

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
    "Log_Return",
    "Lag_Return_1",
    "Lag_Return_2",
    "Lag_Return_3",
    "Realized_Vol_10",
    "RSI_14",
    "Volume_Z_20",
]
TARGET_COL = "Log_Return"
WALK_FORWARD_FOLDS = 3
WALK_FORWARD_TEST_SIZE = 40
WALK_FORWARD_CNN_EPOCHS = 8
CONFORMAL_ALPHA = 0.10

OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
JOBS_DIR = "outputs/jobs"

API_HOST = "127.0.0.1"
API_PORT = 8000
