import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
EVAL_SPEC_DIR = BASE_DIR / "eval_spec"
SQLITE_DB_PATH = BASE_DIR / "baseline" / "baseline_memories.db"

# Data file paths
MEMORIES_FILE = DATA_DIR / "memories.json"
GROUND_TRUTH_PROBES_FILE = DATA_DIR / "ground_truth_probes.json"
BASELINE_SCORECARD_JSON = REPORTS_DIR / "baseline_scorecard.json"
BASELINE_SCORECARD_MD = REPORTS_DIR / "baseline_scorecard.md"

# Dataset generation parameters
TARGET_MEMORY_COUNT = 600
TARGET_PROBE_COUNT = 120
NUM_SESSIONS = 50

# Baseline parameters
DEFAULT_TOP_K = 5
SIMILARITY_METRIC = "cosine"
EMBEDDING_DIM = 256  # Compact deterministic projection dimension for local embedder

# LLM config
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEFAULT_MODEL = "gemini-2.5-flash"
