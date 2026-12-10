from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
STATISTICS = OUTPUTS / "statistics"
METRICS = OUTPUTS / "metrics"
SHAP_OUTPUTS = OUTPUTS / "shap"
MODELS_OFFICIAL = ROOT / "models" / "official"
MODELS_EXTENDED = ROOT / "models" / "extended"

TRAIN_PATH = DATA_RAW / "train.csv"
TEST_PATH = DATA_RAW / "test.csv"

RANDOM_STATE = 42
ANALYSIS_DATASET = "test"
ML_MODE = "official"

TARGET = "satisfaction"
TARGET_BINARY = "satisfaction_binary"
ID_COLUMNS = ["id", "Unnamed: 0"]

RATING_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

SERVICE_GROUPS = {
    "Trải nghiệm số": [
        "Inflight wifi service",
        "Ease of Online booking",
        "Online boarding",
    ],
    "Trải nghiệm mặt đất": [
        "Departure/Arrival time convenient",
        "Gate location",
        "Checkin service",
        "Baggage handling",
    ],
    "Tiện nghi chuyến bay": [
        "Seat comfort",
        "Food and drink",
        "Inflight entertainment",
        "Leg room service",
        "Cleanliness",
    ],
    "Dịch vụ trên máy bay": [
        "On-board service",
        "Inflight service",
    ],
}

PALETTE = {
    "satisfied": "#0D9488",
    "neutral or dissatisfied": "#EA8A43",
    "neutral_or_dissatisfied": "#EA8A43",
    "ml": "#8271BC",
    "reference": "#94A3B8",
    "background": "#FFFFFF",
    "dark": "#263238",
}


def ensure_directories() -> None:
    for path in [
        DATA_PROCESSED,
        FIGURES,
        TABLES,
        STATISTICS,
        METRICS,
        SHAP_OUTPUTS,
        MODELS_OFFICIAL,
        MODELS_EXTENDED,
    ]:
        path.mkdir(parents=True, exist_ok=True)
