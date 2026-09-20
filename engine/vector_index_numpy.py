"""
NumPy Linear Scan Vector Index for LOCMEM.
Serves as the ground-truth exact baseline (V2_LINEAR_VECTOR_BASELINE)
and default zero-dependency fallback.
"""

from typing import List, Tuple, Optional, Dict
from pathlib import Path
import numpy as np

from engine.vector_index import VectorIndex


class NumPyVectorIndex(VectorIndex):
    """
    In-memory dense linear vector scan using normalized NumPy matrix dot product.
    Guarantees 100% exact cosine similarity and serves as the baseline reference.
    """

    def __init__(self, dim: int = 256):
        super().__init__(dim=dim)
        self.ids: List[str] = []
        self.id_to_idx: Dict[str, int] = {}
        self.matrix: Optional[np.ndarray] = None

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        if len(ids) == 0 or len(vectors) == 0:
            return

        if len(ids) != len(vectors):
            raise ValueError(f"Mismatch between ids count ({len(ids)}) and vectors count ({len(vectors)})")

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        norm_vecs = self._normalize(vectors)

        # Filter out existing IDs or update in place
        new_ids = []
        new_vec_list = []
        for i, mid in enumerate(ids):
            if mid in self.id_to_idx:
                idx = self.id_to_idx[mid]
                if self.matrix is not None:
                    self.matrix[idx] = norm_vecs[i]
            else:
                new_ids.append(mid)
                new_vec_list.append(norm_vecs[i])

        if new_ids:
            new_mat = np.vstack(new_vec_list)
            if self.matrix is None or len(self.ids) == 0:
                self.matrix = new_mat
                self.ids = list(new_ids)
                self.id_to_idx = {mid: i for i, mid in enumerate(self.ids)}
            else:
                start_idx = len(self.ids)
                self.matrix = np.vstack([self.matrix, new_mat])
                for j, mid in enumerate(new_ids):
                    self.id_to_idx[mid] = start_idx + j
                self.ids.extend(new_ids)

    def remove(self, ids: List[str]) -> None:
        if not ids or self.matrix is None or len(self.ids) == 0:
            return

        remove_set = set(ids)
        keep_indices = [i for i, mid in enumerate(self.ids) if mid not in remove_set]

        if len(keep_indices) == len(self.ids):
            return

        if not keep_indices:
            self.matrix = None
            self.ids = []
            self.id_to_idx = {}
            return

        self.matrix = self.matrix[keep_indices]
        self.ids = [self.ids[i] for i in keep_indices]
        self.id_to_idx = {mid: i for i, mid in enumerate(self.ids)}

    def search(self, query_vector: np.ndarray, k: int = 25) -> List[Tuple[str, float]]:
        if self.matrix is None or len(self.ids) == 0:
            return []

        q = query_vector.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        sims = np.dot(self.matrix, q)
        top_k = min(k, len(self.ids))
        if top_k <= 0:
            return []

        # Sort descending
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.ids[i], float(sims[i])) for i in top_idx]

    def rebuild(self, ids: List[str], vectors: np.ndarray) -> None:
        self.matrix = None
        self.ids = []
        self.id_to_idx = {}
        self.add(ids, vectors)

    def save(self, path: Optional[str] = None) -> None:
        if not path:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mat = self.matrix if self.matrix is not None else np.empty((0, self.dim), dtype=np.float32)
        np.savez_compressed(str(p), ids=np.array(self.ids, dtype=object), matrix=mat)

    def load(self, path: Optional[str] = None) -> None:
        if not path:
            return
        p = Path(path)
        if not p.exists():
            return
        data = np.load(str(p), allow_pickle=True)
        self.ids = list(data["ids"])
        mat = data["matrix"]
        self.matrix = mat if mat.size > 0 else None
        self.id_to_idx = {mid: i for i, mid in enumerate(self.ids)}

    def size(self) -> int:
        return len(self.ids)
