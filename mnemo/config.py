"""
Engine Configuration for LOCMEM V1.
Defines paths, retrieval scoring weights, gating thresholds, and embedding dimensions.
"""

import os
from pathlib import Path

# Base Paths
ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE_DIR.parent
DATA_DIR = (PROJECT_ROOT / "benchmarks" / "v0_canonical" / "data") if (PROJECT_ROOT / "benchmarks" / "v0_canonical" / "data").exists() else (PROJECT_ROOT / "bemchmarkV0" / "data")
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_DB_PATH = ENGINE_DIR / "mnemo.db"

# Ensure reports directory exists
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset references from Benchmark V0
MEMORIES_FILE = DATA_DIR / "memories.json"
GROUND_TRUTH_PROBES_FILE = DATA_DIR / "ground_truth_probes.json"

# Vector / Embedder Config
EMBEDDING_DIM = 256
SIMILARITY_METRIC = "cosine"
VECTOR_BACKEND = os.environ.get("MNEMO_VECTOR_BACKEND", os.environ.get("LOCMEM_VECTOR_BACKEND", "numpy"))
ANN_CANDIDATE_K = 25
CANDIDATE_MULTIPLIER = 5

# LLM Config (Optional)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEFAULT_MODEL = "gemini-2.5-flash"

# Gating Thresholds
GATE_KEEP_THRESHOLD = 0.50
GATE_NOISE_THRESHOLD = 0.35

# Retrieval Scoring Weights
# final_score = similarity * w_sim * w_state * w_temporal * w_confidence * w_importance
WEIGHT_SIMILARITY = 1.0
WEIGHT_RELEVANCE = 1.0

# State Weights
STATE_WEIGHTS = {
    "ACTIVE": 1.0,
    "SUPERSEDED": 0.05,
    "EXPIRED": 0.02,
    "ARCHIVED": 0.0,
    "CONFLICTED": 0.40
}

# State weights when query is specifically HISTORICAL
HISTORICAL_STATE_WEIGHTS = {
    "ACTIVE": 0.9,
    "SUPERSEDED": 1.0,
    "EXPIRED": 0.9,
    "ARCHIVED": 0.1,
    "CONFLICTED": 0.5
}

# Retrieval Cutoffs
MIN_RELEVANCE_SCORE = 0.02
DEFAULT_TOP_K = 5
MAX_CONTEXT_MEMORIES = 3
