"""
Indexed Approximate Nearest Neighbor (ANN) Vector Search for LOCMEM.
Implements SqliteVecIndex using the C-accelerated sqlite-vec extension.
"""

from typing import List, Tuple, Optional
from pathlib import Path
import sqlite3
import numpy as np

from engine.vector_index import VectorIndex

try:
    import sqlite_vec
    HAS_SQLITE_VEC = True
except ImportError:
    HAS_SQLITE_VEC = False


class SqliteVecIndex(VectorIndex):
    """
    Embedded ANN vector index using sqlite-vec virtual table (vec0).
    Executes in-process C-accelerated vector search directly inside SQLite.
    """

    def __init__(self, db_path: Optional[str] = None, conn: Optional[sqlite3.Connection] = None, dim: int = 256):
        super().__init__(dim=dim)
        if not HAS_SQLITE_VEC:
            raise ImportError("sqlite-vec is not installed. Install via 'pip install sqlite-vec'")

        self.db_path = str(db_path) if db_path else None
        self._external_conn = conn
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._external_conn is not None:
            return self._external_conn
        if self.db_path:
            if not hasattr(self, "_db_conn") or self._db_conn is None:
                self._db_conn = sqlite3.connect(self.db_path, check_same_thread=False)
                self._load_extension(self._db_conn)
            return self._db_conn
        # Fallback in-memory
        if not hasattr(self, "_mem_conn") or self._mem_conn is None:
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._load_extension(self._mem_conn)
        return self._mem_conn

    def _load_extension(self, conn: sqlite3.Connection):
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)

    def _init_db(self):
        conn = self._get_conn()
        try:
            self._load_extension(conn)
        except Exception:
            pass
        with conn:
            conn.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_memories USING vec0(
                    id TEXT PRIMARY KEY,
                    embedding float[{self.dim}] distance_metric=cosine
                )
            """)

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm > 0:
            return (vector / norm).astype(np.float32)
        return vector.astype(np.float32)

    def add(self, ids: List[str], vectors: np.ndarray) -> None:
        if len(ids) == 0 or len(vectors) == 0:
            return

        if len(ids) != len(vectors):
            raise ValueError(f"Mismatch between ids count ({len(ids)}) and vectors count ({len(vectors)})")

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        conn = self._get_conn()
        batch_size = 500
        with conn:
            for start in range(0, len(ids), batch_size):
                chunk_ids = ids[start:start + batch_size]
                chunk_vecs = vectors[start:start + batch_size]

                # Delete existing to prevent UNIQUE constraint failure on vec0
                placeholders = ",".join("?" for _ in chunk_ids)
                conn.execute(f"DELETE FROM vec_memories WHERE id IN ({placeholders})", chunk_ids)

                rows_to_insert = [
                    (mid, self._normalize(chunk_vecs[i]))
                    for i, mid in enumerate(chunk_ids)
                ]
                conn.executemany("INSERT INTO vec_memories(id, embedding) VALUES (?, ?)", rows_to_insert)

    def remove(self, ids: List[str]) -> None:
        if not ids:
            return
        conn = self._get_conn()
        batch_size = 500
        with conn:
            for start in range(0, len(ids), batch_size):
                chunk_ids = ids[start:start + batch_size]
                placeholders = ",".join("?" for _ in chunk_ids)
                conn.execute(f"DELETE FROM vec_memories WHERE id IN ({placeholders})", chunk_ids)

    def search(self, query_vector: np.ndarray, k: int = 25) -> List[Tuple[str, float]]:
        conn = self._get_conn()
        q_norm = self._normalize(query_vector)

        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, distance
                FROM vec_memories
                WHERE embedding MATCH ?
                ORDER BY distance
                LIMIT ?
            """, (q_norm, k))
            rows = cursor.fetchall()
            # Convert cosine distance to cosine similarity: sim = 1.0 - distance
            return [(r[0], max(-1.0, min(1.0, float(1.0 - r[1])))) for r in rows]
        except Exception:
            return []

    def rebuild(self, ids: List[str], vectors: np.ndarray) -> None:
        conn = self._get_conn()
        with conn:
            conn.execute("DROP TABLE IF EXISTS vec_memories")
            conn.execute(f"""
                CREATE VIRTUAL TABLE vec_memories USING vec0(
                    id TEXT PRIMARY KEY,
                    embedding float[{self.dim}] distance_metric=cosine
                )
            """)
        self.add(ids, vectors)

    def rebuild_from_sqlite_table(self, base_table: str = "memories") -> int:
        """
        Self-healing recovery: repopulates the vector index directly from SQLite base table.
        """
        conn = self._get_conn()
        with conn:
            conn.execute("DROP TABLE IF EXISTS vec_memories")
            conn.execute(f"""
                CREATE VIRTUAL TABLE vec_memories USING vec0(
                    id TEXT PRIMARY KEY,
                    embedding float[{self.dim}] distance_metric=cosine
                )
            """)
            cursor = conn.cursor()
            cursor.execute(f"SELECT id, embedding FROM {base_table} WHERE embedding IS NOT NULL")
            total_rebuilt = 0
            while True:
                rows = cursor.fetchmany(25000)
                if not rows:
                    break
                items = []
                for r in rows:
                    mid = r[0] if isinstance(r, (tuple, list)) else r["id"]
                    blob = r[1] if isinstance(r, (tuple, list)) else r["embedding"]
                    if blob:
                        v = np.frombuffer(blob, dtype=np.float32)
                        items.append((mid, self._normalize(v)))
                if items:
                    conn.executemany("INSERT INTO vec_memories(id, embedding) VALUES (?, ?)", items)
                    total_rebuilt += len(items)
            return total_rebuilt

    def save(self, path: Optional[str] = None) -> None:
        # State is committed directly inside the SQLite database connection
        conn = self._get_conn()
        conn.commit()

    def load(self, path: Optional[str] = None) -> None:
        if path and Path(path).exists():
            self.db_path = str(path)
        self._init_db()

    def size(self) -> int:
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM vec_memories")
            row = cursor.fetchone()
            return int(row[0]) if row else 0
        except Exception:
            return 0
