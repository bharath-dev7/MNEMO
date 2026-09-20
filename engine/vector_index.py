"""
Vector Index Interface for LOCMEM.
Defines the abstract base class for pluggable vector search backends
(e.g., NumPy linear scan, sqlite-vec ANN, HNSW).
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Any
import numpy as np


class VectorIndex(ABC):
    """
    Abstract contract for vector similarity indexing and candidate retrieval.
    The index only answers approximate/exact similarity queries and does NOT
    manage memory lifecycle or reasoning.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    @abstractmethod
    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        """
        Adds vectors to the index associated with unique memory IDs.
        Vectors must have shape (N, dim) and will be normalized if necessary.
        """
        pass

    @abstractmethod
    def remove(self, ids: List[str]) -> None:
        """
        Removes vectors for the specified IDs from the index.
        """
        pass

    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int = 25) -> List[Tuple[str, float]]:
        """
        Searches for the top-k most similar vector candidates.
        Returns a list of (memory_id, cosine_similarity) tuples sorted descending.
        Cosine similarity values should be in [-1.0, 1.0], typically [0.0, 1.0].
        """
        pass

    @abstractmethod
    def rebuild(self, ids: List[str], vectors: np.ndarray) -> None:
        """
        Completely clears the index and rebuilds it with the provided IDs and vectors.
        """
        pass

    @abstractmethod
    def save(self, path: Optional[str] = None) -> None:
        """
        Persists the index state to disk if applicable.
        """
        pass

    @abstractmethod
    def load(self, path: Optional[str] = None) -> None:
        """
        Loads the index state from disk if applicable.
        """
        pass

    @abstractmethod
    def size(self) -> int:
        """
        Returns the total number of indexed vector elements.
        """
        pass


def get_vector_index(
    backend: str = "numpy",
    dim: int = 256,
    db_path: Optional[str] = None,
    conn: Optional[Any] = None
) -> VectorIndex:
    """
    Factory creating a VectorIndex instance according to backend specification:
    - 'numpy': In-memory linear scan (exact, zero extra dependencies, baseline reference)
    - 'sqlite_vec': C-accelerated embedded vector search via sqlite-vec
    """
    backend_clean = backend.lower().strip()
    if backend_clean in ("sqlite_vec", "sqlite-vec", "ann"):
        try:
            from engine.vector_index_ann import SqliteVecIndex
            return SqliteVecIndex(db_path=db_path, conn=conn, dim=dim)
        except Exception:
            # Fall back to NumPy
            from engine.vector_index_numpy import NumPyVectorIndex
            return NumPyVectorIndex(dim=dim)

    from engine.vector_index_numpy import NumPyVectorIndex
    return NumPyVectorIndex(dim=dim)

