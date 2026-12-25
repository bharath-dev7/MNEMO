"""
SQLite Vector & Structured Store for LOCMEM V1.
Stores memories, vector embeddings, relational links, and full retrieval provenance.
"""

import json
import sqlite3
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

from mnemo.config import DEFAULT_DB_PATH, VECTOR_BACKEND
from mnemo.models import MemoryRecordV1, MemoryStatus, MemoryType, RetrievalProvenance
from mnemo.vector_index import VectorIndex, get_vector_index

class SQLiteMemoryStore:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        vector_index: Optional[VectorIndex] = None,
        vector_backend: Optional[str] = None,
        dim: int = 256
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._init_db()

        backend = vector_backend or VECTOR_BACKEND
        if vector_index is not None:
            self.vector_index = vector_index
        else:
            self.vector_index = get_vector_index(
                backend=backend,
                dim=self.dim,
                db_path=str(self.db_path)
            )

        self._vector_cache = {
            "ids": [],
            "matrix": None,
            "status": [],
            "is_valid": False
        }
        # The NumPy index is process-local. Restore it before accepting writes;
        # otherwise a new write after restart hides all older vectors.
        if backend == "numpy" and vector_index is None:
            self.rebuild_vector_index()

    def invalidate_cache(self):
        """Invalidates the in-memory vector index cache."""
        self._vector_cache["is_valid"] = False

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    source TEXT,
                    created_at TEXT NOT NULL,
                    valid_from TEXT,
                    valid_until TEXT,
                    status TEXT NOT NULL,
                    confidence REAL,
                    importance REAL,
                    fact_key TEXT,
                    supersedes TEXT,
                    superseded_by TEXT,
                    related_memory_ids TEXT,
                    conflicts_with TEXT,
                    metadata TEXT,
                    embedding BLOB
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_fact_key ON memories(fact_key)
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS retrieval_provenance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    similarity_score REAL,
                    final_score REAL,
                    retrieval_rank INTEGER,
                    reason TEXT,
                    breakdown TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecordV1:
        return MemoryRecordV1(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            source=row["source"] or "conversation",
            created_at=row["created_at"],
            valid_from=row["valid_from"],
            valid_until=row["valid_until"],
            status=MemoryStatus(row["status"]),
            confidence=float(row["confidence"]) if row["confidence"] is not None else 1.0,
            importance=float(row["importance"]) if row["importance"] is not None else 0.5,
            embedding=row["embedding"],
            related_memory_ids=json.loads(row["related_memory_ids"]) if row["related_memory_ids"] else [],
            supersedes=row["supersedes"],
            superseded_by=row["superseded_by"],
            conflicts_with=json.loads(row["conflicts_with"]) if row["conflicts_with"] else [],
            fact_key=row["fact_key"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {}
        )

    def upsert_memory(self, memory: MemoryRecordV1):
        """Inserts or updates a memory record with its embedding and relational links."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO memories (
                    id, content, memory_type, source, created_at, valid_from, valid_until,
                    status, confidence, importance, fact_key, supersedes, superseded_by,
                    related_memory_ids, conflicts_with, metadata, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                memory.id,
                memory.content,
                memory.memory_type.value if hasattr(memory.memory_type, "value") else str(memory.memory_type),
                memory.source,
                memory.created_at,
                memory.valid_from,
                memory.valid_until,
                memory.status.value if hasattr(memory.status, "value") else str(memory.status),
                memory.confidence,
                memory.importance,
                memory.fact_key,
                memory.supersedes,
                memory.superseded_by,
                json.dumps(memory.related_memory_ids),
                json.dumps(memory.conflicts_with),
                json.dumps(memory.metadata),
                memory.embedding
            ))
            conn.commit()
        if memory.embedding:
            try:
                emb_vec = np.frombuffer(memory.embedding, dtype=np.float32).reshape(1, -1)
                self.vector_index.add([memory.id], emb_vec)
            except Exception:
                pass
        self.invalidate_cache()

    def delete_memory(self, memory_id: str):
        """Deletes a memory record and removes its vector from the index."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
        try:
            self.vector_index.remove([memory_id])
        except Exception:
            pass
        self.invalidate_cache()

    def get_memory(self, memory_id: str) -> Optional[MemoryRecordV1]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM memories WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            if row:
                return self._row_to_memory(row)
            return None

    def update_status(
        self,
        memory_id: str,
        status: MemoryStatus,
        superseded_by: Optional[str] = None,
        supersedes: Optional[str] = None
    ):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            updates = ["status = ?"]
            params: List[Any] = [status.value if hasattr(status, "value") else str(status)]

            if superseded_by is not None:
                updates.append("superseded_by = ?")
                params.append(superseded_by)
            if supersedes is not None:
                updates.append("supersedes = ?")
                params.append(supersedes)

            params.append(memory_id)
            query = f"UPDATE memories SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(query, params)
            conn.commit()
        self.invalidate_cache()

    def add_conflict_link(self, id_a: str, id_b: str):
        """Bi-directionally registers a conflict between two memories."""
        mem_a = self.get_memory(id_a)
        mem_b = self.get_memory(id_b)
        if mem_a and id_b not in mem_a.conflicts_with:
            mem_a.conflicts_with.append(id_b)
            self.upsert_memory(mem_a)
        if mem_b and id_a not in mem_b.conflicts_with:
            mem_b.conflicts_with.append(id_a)
            self.upsert_memory(mem_b)

    def add_related_link(self, id_a: str, id_b: str):
        """Bi-directionally registers a relationship link between two memories."""
        mem_a = self.get_memory(id_a)
        mem_b = self.get_memory(id_b)
        if mem_a and id_b not in mem_a.related_memory_ids:
            mem_a.related_memory_ids.append(id_b)
            self.upsert_memory(mem_a)
        if mem_b and id_a not in mem_b.related_memory_ids:
            mem_b.related_memory_ids.append(id_a)
            self.upsert_memory(mem_b)

    def find_by_fact_key(self, fact_key: str, status_filter: Optional[List[str]] = None) -> List[MemoryRecordV1]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if status_filter:
                placeholders = ",".join("?" for _ in status_filter)
                cursor.execute(f"SELECT * FROM memories WHERE fact_key = ? AND status IN ({placeholders})", [fact_key] + status_filter)
            else:
                cursor.execute("SELECT * FROM memories WHERE fact_key = ?", (fact_key,))
            return [self._row_to_memory(r) for r in cursor.fetchall()]

    def get_memories_by_fact_key(self, fact_key: str, status_filter: Optional[List[str]] = None) -> List[MemoryRecordV1]:
        return self.find_by_fact_key(fact_key, status_filter)

    def _ensure_vector_cache(self):
        if self._vector_cache["is_valid"] and self._vector_cache["matrix"] is not None:
            return

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, status, embedding FROM memories WHERE embedding IS NOT NULL")
            rows = cursor.fetchall()

        if not rows:
            self._vector_cache = {"ids": [], "matrix": None, "status": [], "is_valid": True}
            return

        ids = []
        statuses = []
        vecs = []
        for r in rows:
            blob = r["embedding"]
            if blob:
                v = np.frombuffer(blob, dtype=np.float32)
                norm = np.linalg.norm(v)
                if norm > 0:
                    ids.append(r["id"])
                    statuses.append(r["status"])
                    vecs.append(v / norm)

        if vecs:
            self._vector_cache = {
                "ids": ids,
                "matrix": np.vstack(vecs),
                "status": statuses,
                "is_valid": True
            }
        else:
            self._vector_cache = {"ids": [], "matrix": None, "status": [], "is_valid": True}

    def get_all(self, status_filter: Optional[List[str]] = None) -> List[MemoryRecordV1]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if status_filter:
                placeholders = ",".join("?" for _ in status_filter)
                cursor.execute(f"SELECT * FROM memories WHERE status IN ({placeholders})", status_filter)
            else:
                cursor.execute("SELECT * FROM memories")
            return [self._row_to_memory(r) for r in cursor.fetchall()]

    def search_candidates(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        status_filter: Optional[List[str]] = None
    ) -> List[Tuple[MemoryRecordV1, float]]:
        """
        Indexed vector candidate retrieval with post-filter hydration.
        Queries the pluggable VectorIndex (NumPy or SqliteVec), retrieves top candidate IDs,
        and hydrates ONLY matching records from SQLite.
        """
        # Self-healing check: if index size is 0, check if SQLite has embeddings
        if self.vector_index.size() == 0:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM memories WHERE embedding IS NOT NULL")
                row = cursor.fetchone()
                if row and row[0] > 0:
                    self.rebuild_vector_index()

        # If status filter is active, fetch extra candidate vectors to account for filtered items
        search_k = top_k * 3 if status_filter else top_k
        candidates = self.vector_index.search(query_vector, k=search_k)

        # Fallback to NumPy cache if vector_index returns empty but cache exists
        if not candidates:
            self._ensure_vector_cache()
            matrix = self._vector_cache.get("matrix")
            ids = self._vector_cache.get("ids", [])
            statuses = self._vector_cache.get("status", [])
            if matrix is not None and len(ids) > 0:
                q_norm = np.linalg.norm(query_vector)
                if q_norm == 0:
                    q_norm = 1.0
                q_vec_norm = query_vector / q_norm
                if status_filter:
                    status_set = set(status_filter)
                    indices = [i for i, s in enumerate(statuses) if s in status_set]
                    if indices:
                        sub_matrix = matrix[indices]
                        sims = np.dot(sub_matrix, q_vec_norm)
                        top_sub_idx = np.argsort(sims)[::-1][:top_k]
                        candidates = [(ids[indices[i]], float(sims[i])) for i in top_sub_idx]
                else:
                    sims = np.dot(matrix, q_vec_norm)
                    top_idx = np.argsort(sims)[::-1][:top_k]
                    candidates = [(ids[i], float(sims[i])) for i in top_idx]

        if not candidates:
            return []

        top_ids = [c[0] for c in candidates]
        top_sims = {c[0]: c[1] for c in candidates}

        # POST-FILTER HYDRATION: Fetch ONLY the matching candidate records from SQLite
        placeholders = ",".join("?" for _ in top_ids)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if status_filter:
                status_placeholders = ",".join("?" for _ in status_filter)
                cursor.execute(
                    f"SELECT * FROM memories WHERE id IN ({placeholders}) AND status IN ({status_placeholders})",
                    top_ids + list(status_filter)
                )
            else:
                cursor.execute(f"SELECT * FROM memories WHERE id IN ({placeholders})", top_ids)
            rows = cursor.fetchall()

        id_to_mem = {r["id"]: self._row_to_memory(r) for r in rows}
        results = []
        for mid in top_ids:
            if mid in id_to_mem:
                results.append((id_to_mem[mid], top_sims[mid]))
                if len(results) >= top_k:
                    break
        return results

    def rebuild_vector_index(self):
        """Rebuilds the vector index from all existing embeddings in SQLite."""
        if hasattr(self.vector_index, "rebuild_from_sqlite_table"):
            try:
                self.vector_index.rebuild_from_sqlite_table("memories")
                return
            except Exception:
                pass

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, embedding FROM memories WHERE embedding IS NOT NULL")
            rows = cursor.fetchall()

        ids = []
        vecs = []
        for r in rows:
            blob = r["embedding"]
            if blob:
                v = np.frombuffer(blob, dtype=np.float32)
                ids.append(r["id"])
                vecs.append(v)

        if vecs:
            mat = np.vstack(vecs)
            self.vector_index.rebuild(ids, mat)
        else:
            self.vector_index.rebuild([], np.empty((0, self.dim), dtype=np.float32))

    def count(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM memories")
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def record_provenance(self, prov: RetrievalProvenance):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO retrieval_provenance (
                    query, memory_id, similarity_score, final_score, retrieval_rank, reason, breakdown
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                prov.query,
                prov.memory_id,
                prov.similarity_score,
                prov.final_score,
                prov.retrieval_rank,
                prov.reason,
                json.dumps(prov.breakdown)
            ))
            conn.commit()

    def count_by_status(self) -> Dict[str, int]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT status, COUNT(*) as cnt FROM memories GROUP BY status")
            return {row["status"]: row["cnt"] for row in cursor.fetchall()}

    def clear(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories")
            cursor.execute("DELETE FROM retrieval_provenance")
            conn.commit()
        self.vector_index.rebuild([], np.empty((0, self.dim), dtype=np.float32))
        self.invalidate_cache()
