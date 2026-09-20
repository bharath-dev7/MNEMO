"""
Component-Level Performance Profiler for LOCMEM V1 (Phase 8).
Empirically profiles and isolates the exact time consumed by each engine component:
1. Embedding Generation (TF-IDF subword n-gram projection)
2. SQLite candidate fetch & deserialization
3. Dense vector dot product
4. Lexical entity matching & word overlap calculation
5. Graph traversal (multi-hop related memories & supersession chains)
6. Multi-factor ranking & scoring
7. Ingestion Memory Gate evaluation
8. Conflict detection & state resolution

Outputs empirical component breakdown for reports/v1_v2_final_analysis.md.
"""

import sys
import time
import json
import sqlite3
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.models import MemoryRecordV1, MemoryStatus, QueryType
from engine.store import SQLiteMemoryStore
from engine.gating import MemoryGate
from engine.temporal import TemporalManager
from engine.ranking import MemoryRanker
from engine.conflict import ConflictDetector
from engine.state import StateManager
from bemchmarkV0.baseline.embedder import LocalDeterministicEmbedder

PROFILE_DB = PROJECT_ROOT / "benchmarks" / "profile_test.db"

def run_performance_profiling(n_trials: int = 200) -> Dict[str, Any]:
    print(f"=== Running Component Performance Profiler ({n_trials} trials each) ===")
    if PROFILE_DB.exists():
        PROFILE_DB.unlink()

    # Pre-seed 3,000 synthetic memories in SQLite store
    store = SQLiteMemoryStore(db_path=PROFILE_DB)
    store.clear()

    embedder = LocalDeterministicEmbedder()
    fit_texts = ["user workstation runs Arch Linux", "database backend is PostgreSQL 16", "cloud provider is GCP Frankfurt"]
    embedder.fit(fit_texts)

    query_text = "What operating system runs on my primary development workstation?"
    q_vec = embedder.embed_text(query_text)

    # Ingest 1,000 memories into store
    memories_list = []
    rng = np.random.RandomState(42)
    sample_vecs = rng.randn(1000, 256).astype(np.float32)
    sample_vecs /= np.linalg.norm(sample_vecs, axis=1, keepdims=True)

    for i in range(1000):
        m = MemoryRecordV1(
            id=f"prof_mem_{i:04d}",
            content=f"System profile item {i}: workstation configured with Linux kernel {i%10} on host alpha.",
            memory_type="STABLE_FACT",
            source="test",
            created_at="2026-01-01T10:00:00Z",
            valid_from="2026-01-01T10:00:00Z",
            valid_until=None,
            status=MemoryStatus.ACTIVE,
            confidence=0.95,
            importance=0.80,
            embedding=sample_vecs[i].tobytes(),
            related_memory_ids=[f"prof_mem_{(i+1)%1000:04d}"] if i % 5 == 0 else [],
            supersedes=f"prof_mem_{i-1:04d}" if i % 10 == 0 and i > 0 else None,
            superseded_by=f"prof_mem_{i+1:04d}" if i % 10 == 9 else None,
            fact_key=f"profile_key_{i%50}"
        )
        memories_list.append(m)
    for m in memories_list:
        store.upsert_memory(m)

    gate = MemoryGate()
    ranker = MemoryRanker()
    conflict_detector = ConflictDetector()
    temporal_manager = TemporalManager()

    timings = {}

    # 1. Embedding Generation
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = embedder.embed_text("What operating system runs on my primary development workstation?")
    t1 = time.perf_counter()
    timings["embedding_generation_ms"] = ((t1 - t0) / n_trials) * 1000.0

    # 2. SQLite Candidate Fetch & Vector Deserialization
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = store.search_candidates(q_vec, top_k=25)
    t1 = time.perf_counter()
    timings["sqlite_vector_search_ms"] = ((t1 - t0) / n_trials) * 1000.0

    # 3. Pure Vector Cosine Dot Product (in-memory matrix scan of 1,000 vectors)
    matrix = np.vstack([sample_vecs])
    t0 = time.perf_counter()
    for _ in range(n_trials * 5):
        _ = np.dot(matrix, q_vec)
    t1 = time.perf_counter()
    timings["raw_matrix_dot_product_ms"] = ((t1 - t0) / (n_trials * 5)) * 1000.0

    # 4. Lexical Entity Matching (word set intersections)
    q_words = set(query_text.lower().split())
    candidates = store.get_all(status_filter=["ACTIVE"])[:50]
    t0 = time.perf_counter()
    for _ in range(n_trials):
        for c in candidates:
            c_words = set(c.content.lower().split())
            _ = q_words.intersection(c_words)
    t1 = time.perf_counter()
    timings["lexical_entity_matching_ms"] = ((t1 - t0) / n_trials) * 1000.0

    # 5. Graph Traversal (Multi-hop and Supersession lookup)
    t0 = time.perf_counter()
    for _ in range(n_trials):
        for mem in candidates[:10]:
            if mem.superseded_by:
                _ = store.get_memory(mem.superseded_by)
            for r_id in mem.related_memory_ids:
                _ = store.get_memory(r_id)
    t1 = time.perf_counter()
    timings["graph_traversal_ms"] = ((t1 - t0) / n_trials) * 1000.0

    # 6. Multi-Factor Ranking & Scoring
    test_mem = memories_list[0]
    t0 = time.perf_counter()
    for _ in range(n_trials * 10):
        _ = ranker.score(test_mem, cosine_similarity=0.85, query_type=QueryType.CURRENT)
    t1 = time.perf_counter()
    timings["ranking_scoring_ms"] = ((t1 - t0) / (n_trials * 10)) * 1000.0

    # 7. Memory Gate Evaluation
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = gate.evaluate("I strictly prefer Python for backend development.")
    t1 = time.perf_counter()
    timings["memory_gate_eval_ms"] = ((t1 - t0) / n_trials) * 1000.0

    # 8. Conflict Detection
    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = conflict_detector.detect_polarity_conflict("I never drink coffee because caffeine gives me anxiety.", "I love drinking coffee every morning.")
    t1 = time.perf_counter()
    timings["conflict_detection_ms"] = ((t1 - t0) / n_trials) * 1000.0

    print("\n--- Empirical Component Timings ---")
    for k, v in timings.items():
        print(f"  {k:30s}: {v:8.3f} ms")

    # Clean up DB
    try:
        import gc
        gc.collect()
        PROFILE_DB.unlink()
    except Exception:
        pass

    return timings

if __name__ == "__main__":
    run_performance_profiling()
