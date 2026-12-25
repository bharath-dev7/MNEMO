"""
Unified Memory Manager for LOCMEM V1.
Coordinating memory gating, ingestion, state resolution, temporal tracking, and selective retrieval.
"""

from typing import Optional, List, Dict, Any
from pathlib import Path

from mnemo.config import (
    DEFAULT_DB_PATH,
    DEFAULT_TOP_K,
    MIN_RELEVANCE_SCORE,
    MAX_CONTEXT_MEMORIES,
    VECTOR_BACKEND,
    ANN_CANDIDATE_K,
    CANDIDATE_MULTIPLIER
)
from mnemo.models import MemoryRecordV1, RetrievalResult, QueryType
from mnemo.store import SQLiteMemoryStore
from mnemo.gating import MemoryGate
from mnemo.temporal import TemporalManager
from mnemo.state import StateManager
from mnemo.conflict import ConflictDetector
from mnemo.ranking import MemoryRanker
from mnemo.retrieval import RetrievalEngine
from mnemo.ingestion import IngestionPipeline
from mnemo.embeddings import LocalDeterministicEmbedder

class MemoryManager:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        embedder: Any = None,
        vector_backend: Optional[str] = None,
        vector_index: Optional[Any] = None,
        dim: Optional[int] = None,
        min_relevance_threshold: float = MIN_RELEVANCE_SCORE,
        max_context_memories: int = MAX_CONTEXT_MEMORIES,
        ann_candidate_k: int = ANN_CANDIDATE_K,
        candidate_multiplier: int = CANDIDATE_MULTIPLIER,
        enable_gate: bool = True,
        enable_temporal: bool = True,
        enable_updates: bool = True,
        enable_conflicts: bool = True,
        enable_state_filtering: bool = True,
        enable_conflict_suppression: bool = True,
        enable_selective_retrieval: bool = True
    ):
        if embedder is None:
            embedder = LocalDeterministicEmbedder(dim=dim or 128)
        actual_dim = dim or getattr(embedder, "dim", 256)
        self.store = SQLiteMemoryStore(
            db_path=db_path,
            vector_index=vector_index,
            vector_backend=vector_backend,
            dim=actual_dim
        )
        self.embedder = embedder
        self.gate = MemoryGate()
        self.temporal_manager = TemporalManager()
        self.state_manager = StateManager()
        self.conflict_detector = ConflictDetector()
        self.ranker = MemoryRanker(temporal_manager=self.temporal_manager)
        
        self.retrieval_engine = RetrievalEngine(
            store=self.store,
            embedder=self.embedder,
            ranker=self.ranker,
            min_relevance_threshold=min_relevance_threshold,
            max_context_memories=max_context_memories,
            ann_candidate_k=ann_candidate_k,
            candidate_multiplier=candidate_multiplier,
            enable_state_filtering=enable_state_filtering,
            enable_conflict_suppression=enable_conflict_suppression,
            enable_selective_retrieval=enable_selective_retrieval
        )
        self.ingestion_pipeline = IngestionPipeline(
            store=self.store,
            embedder=self.embedder,
            gate=self.gate,
            temporal_manager=self.temporal_manager,
            state_manager=self.state_manager,
            conflict_detector=self.conflict_detector,
            enable_gate=enable_gate,
            enable_temporal=enable_temporal,
            enable_updates=enable_updates,
            enable_conflicts=enable_conflicts
        )

    def set_embedder(self, embedder: Any):
        """Updates the vector embedder across pipeline and retrieval engine."""
        self.embedder = embedder
        self.ingestion_pipeline.embedder = embedder
        self.retrieval_engine.embedder = embedder

    def ingest(
        self,
        content: str,
        timestamp: Optional[str] = None,
        record_id: Optional[str] = None,
        declared_category: Optional[str] = None,
        fact_key: Optional[str] = None,
        explicit_supersedes_id: Optional[str] = None,
        explicit_expires_at: Optional[str] = None,
        explicit_conflicts_with_id: Optional[str] = None,
        session_id: Optional[int] = None,
        source: str = "conversation",
        confidence: Optional[float] = None,
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None
    ) -> MemoryRecordV1:
        """Processes content through the 7-stage ingestion pipeline."""
        return self.ingestion_pipeline.ingest_record(
            content=content,
            timestamp=timestamp,
            record_id=record_id,
            declared_category=declared_category,
            fact_key=fact_key,
            explicit_supersedes_id=explicit_supersedes_id,
            explicit_expires_at=explicit_expires_at,
            explicit_conflicts_with_id=explicit_conflicts_with_id,
            session_id=session_id,
            source=source,
            confidence=confidence,
            valid_from=valid_from,
            valid_until=valid_until
        )

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        reference_time: Optional[str] = None
    ) -> RetrievalResult:
        """Selects relevant memories for a query with filtering and provenance."""
        return self.retrieval_engine.retrieve(
            query=query,
            top_k=top_k,
            reference_time=reference_time
        )

    def get_memory(self, memory_id: str) -> Optional[MemoryRecordV1]:
        return self.store.get_memory(memory_id)

    def list_memories(self) -> List[MemoryRecordV1]:
        return self.store.get_all()

    def edit_memory(self, memory_id: str, content: str) -> MemoryRecordV1:
        """Correct a stored record in place and refresh its search vector.

        This is a correction, not a historical supersession event.
        """
        content = " ".join(content.split())
        if not content:
            raise ValueError("Memory text cannot be empty")
        memory = self.store.get_memory(memory_id)
        if memory is None:
            raise KeyError(memory_id)
        memory.content = content
        memory.embedding = self.embedder.embed_text(content).tobytes()
        self.store.upsert_memory(memory)
        return memory

    def delete_memory(self, memory_id: str) -> None:
        if self.store.get_memory(memory_id) is None:
            raise KeyError(memory_id)
        self.store.delete_memory(memory_id)

    def get_status_counts(self) -> Dict[str, int]:
        return self.store.count_by_status()

    def clear(self):
        self.store.clear()
