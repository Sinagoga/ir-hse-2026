from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
FEATURE_CACHE = ROOT / "data" / "processed" / "train_features.pqt"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
