"""Shared constants and paths."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RINGS_PATH = ROOT / "detected_rings.json"
RESULTS_DIR = ROOT / "results"

# Model locations. MODEL_PATH remains an explicit override for hosted or local loading.
LOCAL_MODEL_ID = str(ROOT / "models" / "distilbert_v2")
HF_MODEL_ID = "yaswanthmiriyala/review-authenticity-engine-v2"
MODEL_ID = os.environ.get("MODEL_PATH", HF_MODEL_ID)
HF_MODEL_REVISION = os.environ.get("HF_MODEL_REVISION", "1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7")
MAX_LENGTH = 256

# Conservative CSV upload limits for the public Streamlit demo.
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 2000

# Conservative graph construction limits for the public Streamlit demo.
MAX_GRAPH_USERS = 2000
MAX_GRAPH_CANDIDATE_PAIRS = 50000
MAX_GRAPH_EDGES = 25000

# Decision bands for a single review's fake probability.
# Scores inside the uncertain band are routed to a human instead of auto-labelled.
UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65

# Ring risk bands, applied to the share of planted fakes in a cluster (evaluation only).
CRITICAL_RISK_THRESHOLD = 0.80
HIGH_RISK_THRESHOLD = 0.50
MEDIUM_RISK_THRESHOLD = 0.25

# Heuristics for spotting degenerate paraphrases in the synthetic data.
UNIQUE_WORD_RATIO_THRESHOLD = 0.45
MIN_WORD_COUNT_FOR_RATIO_CHECK = 5
CONSECUTIVE_REPEAT_COUNT = 3

TIER_NAMES = {
    0: "Genuine",
    1: "Planted: template",
    2: "Planted: combinatorial",
    3: "Planted: paraphrased",
}

REPO_URL = "https://github.com/smitkohale/review-authenticity-engine"
MODEL_URL = f"https://huggingface.co/{HF_MODEL_ID}"
NOTEBOOK_URL = f"{REPO_URL}/blob/main/review-authenticity-engine-training.ipynb"
