"""
Crash / Recovery and Persistence Tests for LOCMEM Vector Indexes.
Validates index persistence across process restart and automatic self-healing
rebuild when the vector index is missing or corrupted.
"""

import sqlite3
import numpy as np
from pathlib import Path
from engine.store import SQLiteMemoryStore
from engine.models import MemoryRecordV1, MemoryType, MemoryStatus
from engine.embeddings import LocalDeterministicEmbedder
from engine.vector_index_ann import HAS_SQLITE_VEC

DIM = 64

def test_ann_persistence_and_reload(tmp_path: Path):
    if not HAS_SQLITE_VEC:
        return

    db_path = tmp_path / "persistent_test.db"
    embedder = LocalDeterministicEmbedder(dim=DIM)

    # 1. Open store, insert memories, and query
    store1 = SQLiteMemoryStore(db_path=db_path, vector_backend="ann", dim=DIM)
    for i in range(20):
        vec = embedder.embed_text(f"Memory item {i} saved persistently")
        mem = MemoryRecordV1(
            id=f"p_mem_{i}",
            content=f"Memory item {i} saved persistently",
            memory_type=MemoryType.STABLE_FACT,
            source="user",
            created_at="2026-01-01T00:00:00",
            status=MemoryStatus.ACTIVE,
            embedding=vec.tobytes()
        )
        store1.upsert_memory(mem)

    q_vec = embedder.embed_text("Memory item 5")
    res1 = store1.search_candidates(q_vec, top_k=5)
    top_id_1 = res1[0][0].id

    # 2. Close / discard instance and reopen new store from the same db_path
    del store1
    import gc
    gc.collect()

    store2 = SQLiteMemoryStore(db_path=db_path, vector_backend="ann", dim=DIM)
    assert store2.vector_index.size() == 20

    res2 = store2.search_candidates(q_vec, top_k=5)
    top_id_2 = res2[0][0].id

    assert top_id_1 == top_id_2
    assert [m.id for m, _ in res1] == [m.id for m, _ in res2]


def test_missing_index_automatic_rebuild(tmp_path: Path):
    """
    Simulates case where SQLite memories table exists but the ANN vector table
    was dropped or missing. Store must automatically detect and self-heal rebuild.
    """
    if not HAS_SQLITE_VEC:
        return

    db_path = tmp_path / "corrupted_index.db"
    embedder = LocalDeterministicEmbedder(dim=DIM)

    store = SQLiteMemoryStore(db_path=db_path, vector_backend="ann", dim=DIM)
    for i in range(15):
        vec = embedder.embed_text(f"Critical fact {i} for disaster recovery")
        mem = MemoryRecordV1(
            id=f"dr_{i}",
            content=f"Critical fact {i} for disaster recovery",
            memory_type=MemoryType.STABLE_FACT,
            source="user",
            created_at="2026-01-01T00:00:00",
            status=MemoryStatus.ACTIVE,
            embedding=vec.tobytes()
        )
        store.upsert_memory(mem)

    assert store.count() == 15
    assert store.vector_index.size() == 15

    # Simulate index loss: DROP TABLE vec_memories directly
    conn = store.vector_index._get_conn()
    with conn:
        conn.execute("DROP TABLE vec_memories")

    # Create new store instance pointing to same DB. Index starts empty (0 records).
    reopened_store = SQLiteMemoryStore(db_path=db_path, vector_backend="ann", dim=DIM)
    assert reopened_store.vector_index.size() == 0

    # Querying should trigger self-healing rebuild automatically
    q_vec = embedder.embed_text("Critical fact 3")
    candidates = reopened_store.search_candidates(q_vec, top_k=5)

    assert len(candidates) > 0
    assert candidates[0][0].id == "dr_3"
    assert reopened_store.vector_index.size() == 15
