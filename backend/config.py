import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"
REPORTS_DIR = ROOT_DIR / "reports"

MODEL_VERSION = os.getenv("MODEL_VERSION", "v2")
MODEL_DIR = ROOT_DIR / "models" / MODEL_VERSION

MIN_TEXT_LENGTH = int(os.getenv("MIN_TEXT_LENGTH", "100"))
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.6"))
ABSTAIN_CONFIDENCE_THRESHOLD = float(
    os.getenv("ABSTAIN_CONFIDENCE_THRESHOLD", "0.6")
)
