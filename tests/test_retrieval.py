"""
Unit tests for Selective Retrieval Engine (engine/retrieval.py).
"""

from pathlib import Path
from engine.retrieval import RetrievalEngine
from engine.store import SQLiteMemoryStore
from engine.models import MemoryRecordV1, MemoryStatus, QueryType
from mnemo.embeddings import LocalDeterministicEmbedder

def test_query_classification():
    store = SQLiteMemoryStore()
    embedder = LocalDeterministicEmbedder()
    re = RetrievalEngine(store=store, embedder=embedder)

    assert re.analyze_query("What is Python?") == QueryType.NO_MEMORY_REQUIRED
    assert re.analyze_query("What was my operating system before Linux?") == QueryType.HISTORICAL
    assert re.analyze_query("What programming language do I prefer?") == QueryType.PREFERENCE
    assert re.analyze_query("What is my current laptop model right now?") == QueryType.CURRENT

def test_no_memory_required_early_exit(tmp_path: Path):
    db_path = tmp_path / "test_ret.db"
    store = SQLiteMemoryStore(db_path=db_path)
    embedder = LocalDeterministicEmbedder()
    re = RetrievalEngine(store=store, embedder=embedder)

    res = re.retrieve("What is Python?")
    assert res.is_no_memory_required is True
    assert len(res.memories) == 0
