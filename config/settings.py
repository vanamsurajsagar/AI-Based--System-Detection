"""Central configuration for AI-IDS. All paths and tunable constants live here."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOG_DIR = BASE_DIR / "logs"
DB_PATH = BASE_DIR / "data" / "ids.db"

PROJECT_NAME = "AI-Based Intelligent Intrusion Detection System Using Machine Learning"
PROJECT_SHORT = "AI-IDS"

# --- Dataset conventions (CIC-IDS2017 "MachineLearningCVE" CSV layout) ---
LABEL_COLUMN = "Label"
BENIGN_LABEL = "BENIGN"
# Columns that identify a flow rather than describe its behaviour. They are dropped
# before training so the model cannot memorise hosts/times (data leakage).
IDENTIFIER_COLUMNS = frozenset(
    {"flow id", "source ip", "src ip", "destination ip", "dst ip",
     "source port", "src port", "timestamp"}
)
IP_COLUMN_CANDIDATES = {
    "src_ip": ("source ip", "src ip"),
    "dst_ip": ("destination ip", "dst ip"),
}

# --- Training ---
RANDOM_STATE = 42
TEST_SIZE = 0.25
MIN_CLASS_SAMPLES = 10          # attack families rarer than this are dropped from multiclass
DEFAULT_MAX_PER_CLASS = 30_000  # cap per attack family in the TRAIN split only
DEFAULT_MAX_TEST_ROWS = 100_000
SVM_KNN_MAX_TRAIN_ROWS = 20_000  # SVM/KNN scale badly with rows
TUNING_MAX_ROWS = 30_000

# --- Upload safety ---
MAX_UPLOAD_MB = 100
MAX_UPLOAD_ROWS = 200_000

# --- Alerting ---
LOW_CONFIDENCE_THRESHOLD = 0.60     # below this, severity is lowered one level
VOLUME_ESCALATION_THRESHOLD = 100   # >= this many flows of one type, severity is raised one level
