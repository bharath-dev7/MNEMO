# MNEMO — Local-First Epistemic Memory Engine for AI Agents

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-38%2F38%20passing-brightgreen.svg)](tests/)
[![Architecture](https://img.shields.io/badge/storage-SQLite%20%2B%20sqlite--vec-orange.svg)](docs/architecture.md)

**MNEMO** is a local-first, high-performance persistent memory management engine for conversational AI agents.

Unlike naive RAG systems that indiscriminately index every conversational utterance and blindly retrieve the top-$K$ nearest semantic vectors, MNEMO actively governs the **epistemic lifecycle, temporal validity, supersession graph, and contradiction resolution** of memories before assembling prompt context for LLMs.

---

## Key Features

- **Epistemic Lifecycle Management**: Tracks fact states: `ACTIVE`, `SUPERSEDED`, `EXPIRED`, `ARCHIVED`, `CONFLICTED`.
- **Bidirectional Supersession**: When a user preference or fact mutates (e.g. switching from Windows to Linux, or moving cities), the old fact is superseded and linked to its successor without deleting historical data.
- **Pluggable Vector Index Interface (`VectorIndex`)**: Modular vector layer supporting both contiguous in-memory BLAS (`NumPyVectorIndex`) and in-process C-accelerated SIMD search (`SqliteVecIndex` via `sqlite-vec`).
- **Candidate Oversampling ($5\times$) & Post-Filter Hydration**: Decouples approximate vector retrieval from reasoning. The ANN index only proposes candidates; SQLite hydrates matching records; MNEMO's reasoning layer executes temporal, supersession, confidence, and conflict filtering.
- **Temporal Validity Windows**: Understands temporal bounds (`valid_from`, `valid_until`) to suppress expired situational facts for current queries while preserving them for historical queries.
- **Adversarial Conflict Resolution**: Suppresses low-confidence hearsay from overwriting established high-confidence facts.
- **Crash-Resilient & Self-Healing**: Automatically detects missing or dropped vector index tables and rebuilds them transparently from base SQLite records.
- **100% Local & Private**: Runs entirely in-process on CPU with zero cloud dependencies and bounded RAM consumption.

---

## Architecture Overview

```text
                    ┌───────────────────┐
                    │      Query        │
                    └─────────┬─────────┘
                              ↓
                    ┌───────────────────┐
                    │  Query Embedding  │
                    └─────────┬─────────┘
                              ↓
                    ┌───────────────────┐
                    │   Vector Index    │
                    │   NumPy / ANN     │
                    └─────────┬─────────┘
                              ↓
                    Candidate Memory IDs
                              ↓
                    ┌───────────────────┐
                    │ SQLite Hydration  │
                    └─────────┬─────────┘
                              ↓
              ┌──────────────────────────────┐
              │   MNEMO Reasoning Layer      │
              │                              │
              │ Temporal State               │
              │ Supersession Graph           │
              │ Epistemic Confidence Factor  │
              │ Conflict Resolution          │
              │ Multi-Factor Ranking         │
              └──────────────┬───────────────┘
                             ↓
                       Final Context
                             ↓
                            LLM
```

---

## Repository Structure

The codebase is organized into clean, modular layers:

```text
MNEMO/
├── mnemo/                     # [MAIN ENGINE] Core production library
│   ├── __init__.py            # Public API exports
│   ├── models.py              # Pydantic schemas (MemoryRecordV1, MemoryStatus, etc.)
│   ├── manager.py             # Unified MemoryManager controller
│   ├── store.py               # SQLiteMemoryStore with vector indexing & hydration
│   ├── retrieval.py           # Selective RetrievalEngine with candidate oversampling
│   ├── ranking.py             # MemoryRanker with multi-factor scoring
│   ├── ingestion.py           # 7-stage IngestionPipeline
│   ├── gating.py              # Deterministic MemoryGate (KEEP / DISCARD / TEMPORARY)
│   ├── state.py               # StateManager (supersession continuity)
│   ├── conflict.py            # ConflictDetector (contradiction resolution)
│   ├── temporal.py            # TemporalManager (validity windows & expiration)
│   ├── agent.py               # IntelligentMemoryAgent & MemoryContextBuilder
│   ├── config.py              # Global configuration & defaults
│   ├── embeddings.py          # Deterministic, semantic, and cloud embedders
│   ├── adapters.py            # Local & cloud LLM adapters
│   ├── vector_index.py        # Pluggable VectorIndex ABC
│   ├── vector_index_numpy.py  # NumPy linear vector baseline backend
│   └── vector_index_ann.py    # sqlite-vec in-process SIMD ANN backend
│
├── tests/                     # [TESTING] 38 automated unit & regression tests
│   ├── run_tests.py           # Standalone test runner
│   ├── test_vector_index.py   # VectorIndex conformance & sizing tests
│   ├── test_ann_retrieval.py  # Candidate retrieval & oversampling tests
│   ├── test_index_persistence.py # Process restart & self-healing recovery tests
│   ├── test_index_updates.py  # Incremental updates & deletion sync tests
│   ├── test_ann_regression.py # 6 critical memory correctness scenarios
│   ├── test_conflict.py       # Contradiction detection & correction tests
│   ├── test_context.py        # Prompt context builder formatting tests
│   ├── test_gating.py         # Memory gating & noise filtering tests
│   ├── test_integration.py    # End-to-end OS mutations & temporal expirations
│   ├── test_provenance.py     # Audit logging & provenance tests
│   ├── test_ranking.py        # Epistemic scoring & historical queries
│   ├── test_retrieval.py      # Query classification & selective early exit
│   ├── test_state.py          # Supersession pointer integrity tests
│   └── test_temporal.py       # Temporal validity extraction & scoring tests
│
├── benchmarks/                # [BENCHMARKING & EVALUATION]
│   ├── run_v21_ann.py         # Single-command 600-250k Scalability & Ablation Benchmark
│   ├── benchmark_scalability.py # V2 scalability ladder
│   ├── benchmark_adversarial.py # 7 edge-case adversarial evaluation
│   ├── benchmark_realistic.py   # Organic longitudinal conversation stream
│   ├── benchmark_profiler.py    # Bottleneck profiling & latency decomposition
│   ├── benchmark_ingestion.py   # 500-sample ingestion gate scorecard
│   ├── benchmark_local_llm.py   # Ollama / local model evaluation
│   ├── v0_canonical/          # Original Benchmark V0 (600 memories / 120 probes)
│   ├── v1_synthetic/          # Synthetic Benchmark V1 ablation runs
│   └── v2_evaluation/         # Benchmark V2 (3,001 memories / 300 probes)
│
├── docs/                      # Architectural & performance documentation
├── reports/                   # Empirical scorecards (Markdown & JSON)
├── pyproject.toml             # Standard PEP 621 package specification
└── README.md
```

---

## Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/bharath-dev7/MNEMO.git
cd MNEMO

# Install in editable mode
pip install -e .

# (Optional) Install sqlite-vec for in-process SIMD vector indexing
pip install sqlite-vec
```

### 2. Python Usage

```python
from mnemo import MemoryManager

# Initialize with in-process ANN backend (or vector_backend="numpy")
manager = MemoryManager(vector_backend="ann")

# 1. Ingest stable facts
manager.ingest(
    content="User's primary programming language is Python.",
    fact_key="primary_language",
    confidence=1.0
)

# 2. Ingest temporal facts (2024 -> 2025)
manager.ingest(
    content="I live in Hyderabad.",
    timestamp="2024-06-01T00:00:00",
    fact_key="current_location",
    valid_from="2024-01-01T00:00:00",
    valid_until="2024-12-31T23:59:59"
)
manager.ingest(
    content="I moved to Bengaluru in 2025.",
    timestamp="2025-01-15T00:00:00",
    fact_key="current_location",
    valid_from="2025-01-01T00:00:00"
)

# 3. Retrieve for current state (reference time: 2025)
result = manager.retrieve("Where do I currently live?", reference_time="2025-06-01T00:00:00")
print(result.memories[0].content)
# Output: "I moved to Bengaluru in 2025."

# 4. Retrieve for historical state
past_result = manager.retrieve("Where did I live previously?", reference_time="2025-06-01T00:00:00")
print(past_result.memories[0].content)
# Output: "I live in Hyderabad."
```

---

## Empirical Scalability & Benchmark Ladder

Measured via `python benchmarks/run_v21_ann.py` on Windows 11 (Python 3.14.2, 8 CPU cores, 7.83 GB RAM):

| Scale (Memories) | Baseline p50 | ANN p50 | Baseline p95 | ANN p95 | Recall@25 | Needle Accuracy | Index Overhead | Process RAM (ANN) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **600** | 87.3 ms | **85.4 ms** | 204.3 ms | **195.9 ms** | **100.0%** | **100%** | +1.1 MB | 314 MB |
| **5,000** | 170.7 ms | **194.3 ms** | 240.6 ms | **229.4 ms** | **100.0%** | **100%** | +5.5 MB | 406 MB |
| **25,000** | 446.3 ms | **573.9 ms** | 578.6 ms | **733.7 ms** | **100.0%** | **100%** | +27.4 MB | 349 MB |
| **100,000** | 1,621.0 ms | **1,638.5 ms** | 1,993.2 ms | **2,204.7 ms** | **100.0%** | **100%** | +107.6 MB | 322 MB |
| **250,000** | 3,593.3 ms | **4,226.6 ms** | 4,683.1 ms | **5,025.9 ms** | **100.0%** | **100%** | +269.2 MB | 343 MB |

### Highlights:
- **100.0% Candidate Recall**: Candidate oversampling ($5\times$) ensures ANN candidate retrieval achieves identical recall to linear vector scanning.
- **42% Lower Memory Consumption**: `sqlite-vec` consumed **343 MB RAM RSS** at 250k memories compared to **592 MB** for NumPy, avoiding contiguous RAM matrix exhaustion.
- **Fast Indexing**: 250,000 vectors indexed in **7.95 seconds** ($0.032\text{ ms/vector}$).

---

## Running the Automated Test Suite

MNEMO comes with 38 comprehensive unit, integration, persistence, and regression tests:

```bash
python tests/run_tests.py
```

Expected output:
```text
========================================
Total: 38 | Passed: 38 | Failed: 0
========================================

All unit and integration tests passed successfully!
```

---

## Running Scalability & Ablation Benchmarks

Run the complete, single-command benchmark comparing Linear vs. ANN across 600, 5K, 25K, 100K, and 250K records:

```bash
python benchmarks/run_v21_ann.py
```

Automated reports are written to:
- [`reports/v21_ann_benchmark.md`](reports/v21_ann_benchmark.md)
- [`reports/v21_ann_benchmark.json`](reports/v21_ann_benchmark.json)

---

## Documentation

- [Architecture Guide](docs/architecture.md)
- [Performance & Scalability Report](docs/performance.md)
- [Memory Lifecycle Rules](docs/memory-lifecycle.md)
- [Design Decisions](docs/design-decisions.md)
- [Selective Retrieval Pipeline](docs/retrieval.md)

---

## License

MIT License. Designed and developed for robust, private, and local conversational agent memory.
