"""Project-wide settings. Every script and the web app import paths and constants from here.

The folder layout is the same one the Colab notebook writes to Google Drive, so you can point
NEWSSENSE_HOME at the notebook's folder (or copy files from it) and the app will find everything.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("NEWSSENSE_HOME", ROOT / "artifacts"))

DATA_DIR = HOME / "data"
MODELS_DIR = HOME / "models"
RESULTS_DIR = HOME / "results"
FEEDBACK_DIR = HOME / "feedback"
DB_PATH = HOME / "newssense.db"

SEED = 42
VAL_SIZE = 0.10                     # 10% of the training data is the fixed validation set
CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
NUM_CLASSES = len(CLASS_NAMES)

FAMILIES = ["TF-IDF + SVM", "fastText", "BERT"]
ALL_KEYS = ["svm_unigram", "svm_bigram", "fasttext_unigram", "fasttext_bigram", "bert"]
TARGET_ACCEPTED_ACC = 0.98          # auto-accepted predictions should be at least 98% correct (on validation)

SELECTED_PATH = RESULTS_DIR / "selected_models.json"       # family -> best variant (chosen on validation)
TEMPERATURES_PATH = RESULTS_DIR / "temperatures.json"
THRESHOLDS_PATH = RESULTS_DIR / "thresholds.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"                 # everything the Results page shows


def ensure_dirs():
    for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FEEDBACK_DIR):
        d.mkdir(parents=True, exist_ok=True)
