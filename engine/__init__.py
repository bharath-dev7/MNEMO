"""
LOCMEM: Local-first, high-performance persistent memory engine for AI agents.
"""

from .models import (
    MemoryRecordV1,
    MemoryStatus,
    MemoryType,
    GateAction,
    QueryType,
    RetrievalResult,
    RetrievalProvenance,
)
from .store import SQLiteMemoryStore
from .manager import MemoryManager
from .retrieval import RetrievalEngine
from .ingestion import IngestionPipeline
from .embeddings import (
    BaseEmbedder,
    LocalDeterministicEmbedder,
    LocalSemanticEmbedder,
    GeminiEmbedder,
    get_default_embedder,
)
from .adapters import (
    BaseLLMAdapter,
    CloudLLMAdapter,
    LocalOllamaAdapter,
    LocalDeterministicAdapter,
    get_best_available_adapter,
)
from .agent import IntelligentMemoryAgent, MemoryContextBuilder
from .vector_index import VectorIndex, get_vector_index
from .vector_index_numpy import NumPyVectorIndex
from .vector_index_ann import SqliteVecIndex

# Convenience alias
MemoryAgent = IntelligentMemoryAgent

__version__ = "2.1.0"

__all__ = [
    "MemoryManager",
    "MemoryRecordV1",
    "MemoryStatus",
    "MemoryType",
    "GateAction",
    "QueryType",
    "RetrievalResult",
    "RetrievalProvenance",
    "SQLiteMemoryStore",
    "RetrievalEngine",
    "IngestionPipeline",
    "BaseEmbedder",
    "LocalDeterministicEmbedder",
    "LocalSemanticEmbedder",
    "GeminiEmbedder",
    "get_default_embedder",
    "BaseLLMAdapter",
    "CloudLLMAdapter",
    "LocalOllamaAdapter",
    "LocalDeterministicAdapter",
    "get_best_available_adapter",
    "IntelligentMemoryAgent",
    "MemoryAgent",
    "MemoryContextBuilder",
    "VectorIndex",
    "NumPyVectorIndex",
    "SqliteVecIndex",
    "get_vector_index",
]
