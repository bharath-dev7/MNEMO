"""
Unit tests for Retrieval Provenance (engine/store.py and engine/models.py).
"""

from pathlib import Path
from engine.store import SQLiteMemoryStore
from engine.models import RetrievalProvenance

def test_provenance_recording(tmp_path: Path):
    db_path = tmp_path / "test_prov.db"
    store = SQLiteMemoryStore(db_path=db_path)

    prov = RetrievalProvenance(
        query="What OS do I use?",
        memory_id="mem_123",
        similarity_score=0.88,
        final_score=0.85,
        retrieval_rank=1,
        reason="Active preference match",
        breakdown={"similarity": 0.88, "state_weight": 1.0}
    )

    store.record_provenance(prov)

    # Verify directly from DB
    with store._get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM retrieval_provenance WHERE memory_id = 'mem_123'")
        row = cursor.fetchone()
        assert row is not None
        assert row["query"] == "What OS do I use?"
        assert row["retrieval_rank"] == 1
