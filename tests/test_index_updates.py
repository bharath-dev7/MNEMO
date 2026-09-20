"""
Tests for Incremental Index Updates, Deletions, and Lifecycle Synchronization.
"""

from pathlib import Path
from engine.store import SQLiteMemoryStore
from engine.models import MemoryRecordV1, MemoryType, MemoryStatus
from engine.embeddings import LocalDeterministicEmbedder
from engine.vector_index_ann import HAS_SQLITE_VEC

DIM = 64

def test_incremental_updates_and_deletions(tmp_path: Path):
    if not HAS_SQLITE_VEC:
        return

    embedder = LocalDeterministicEmbedder(dim=DIM)
    store = SQLiteMemoryStore(db_path=tmp_path / "sync_test.db", vector_backend="ann", dim=DIM)

    # 1. Initial 10 memories
    for i in range(10):
        vec = embedder.embed_text(f"Batch 1 item {i}")
        mem = MemoryRecordV1(
            id=f"b1_{i}",
            content=f"Batch 1 item {i}",
            memory_type=MemoryType.STABLE_FACT,
            source="user",
            created_at="2026-01-01T00:00:00",
            status=MemoryStatus.ACTIVE,
            embedding=vec.tobytes()
        )
        store.upsert_memory(mem)

    assert store.vector_index.size() == 10

    # 2. Incremental insert of 50 more memories
    for i in range(50):
        vec = embedder.embed_text(f"Batch 2 item {i}")
        mem = MemoryRecordV1(
            id=f"b2_{i}",
            content=f"Batch 2 item {i}",
            memory_type=MemoryType.STABLE_FACT,
            source="user",
            created_at="2026-01-02T00:00:00",
            status=MemoryStatus.ACTIVE,
            embedding=vec.tobytes()
        )
        store.upsert_memory(mem)

    assert store.vector_index.size() == 60

    # 3. Query new memories and verify retrievable
    q_vec = embedder.embed_text("Batch 2 item 25")
    cands = store.search_candidates(q_vec, top_k=5)
    assert cands[0][0].id == "b2_25"

    # 4. Delete memory and verify index synchronization
    store.delete_memory("b2_25")
    assert store.vector_index.size() == 59
    cands_after = store.search_candidates(q_vec, top_k=5)
    cand_ids = [m.id for m, _ in cands_after]
    assert "b2_25" not in cand_ids

    # 5. Lifecycle status update: Mark ACTIVE memory as SUPERSEDED
    store.update_status("b1_0", status=MemoryStatus.SUPERSEDED)
    # Status filter ACTIVE should exclude it
    active_cands = store.search_candidates(embedder.embed_text("Batch 1 item 0"), top_k=5, status_filter=["ACTIVE"])
    active_ids = [m.id for m, _ in active_cands]
    assert "b1_0" not in active_ids
