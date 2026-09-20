"""
SQLite Vector Store for Baseline Memory System.
Stores raw memories and vector embeddings, performing flat cosine top-K search.
"""

import sqlite3
import numpy as np
from typing import List, Tuple
from pathlib import Path

from bemchmarkV0.config import SQLITE_DB_PATH
from bemchmarkV0.data.schema import MemoryRecord, MemoryCategory
from bemchmarkV0.baseline.embedder import BaseEmbedder

class SQLiteVectorStore:
    def __init__(self, db_path: Path = SQLITE_DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    session_id INTEGER,
                    timestamp TEXT,
                    content TEXT,
                    category TEXT,
                    fact_key TEXT,
                    is_active INTEGER,
                    supersedes_id TEXT,
                    expires_at TEXT,
                    conflicts_with_id TEXT,
                    embedding BLOB
                )
            """)
            conn.commit()

    def clear(self):
        """Clears all records from database."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories")
            conn.commit()

    def ingest_memories(self, memories: List[MemoryRecord], embedder: BaseEmbedder):
        """
        Naive ingestion: Saves every single memory indiscriminately without filtering,
        deduplication, conflict resolution, or expiration checks.
        """
        texts = [m.content for m in memories]
        embeddings = embedder.embed_batch(texts)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            records_to_insert = []
            for m, emb in zip(memories, embeddings):
                records_to_insert.append((
                    m.id,
                    m.session_id,
                    m.timestamp,
                    m.content,
                    m.category.value,
                    m.fact_key,
                    1 if m.is_active else 0,
                    m.supersedes_id,
                    m.expires_at,
                    m.conflicts_with_id,
                    emb.tobytes()
                ))
            cursor.executemany("""
                INSERT OR REPLACE INTO memories (
                    id, session_id, timestamp, content, category, fact_key,
                    is_active, supersedes_id, expires_at, conflicts_with_id, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, records_to_insert)
            conn.commit()

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[MemoryRecord, float]]:
        """
        Performs brute-force cosine similarity search across all stored memory vectors.
        Returns top-K (MemoryRecord, cosine_similarity).
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, session_id, timestamp, content, category, fact_key,
                       is_active, supersedes_id, expires_at, conflicts_with_id, embedding
                FROM memories
            """)
            rows = cursor.fetchall()

        if not rows:
            return []

        # Vectorized cosine similarity computation
        candidate_records = []
        vectors = []
        for r in rows:
            rec = MemoryRecord(
                id=r[0],
                session_id=r[1],
                timestamp=r[2],
                content=r[3],
                category=MemoryCategory(r[4]),
                fact_key=r[5],
                is_active=bool(r[6]),
                supersedes_id=r[7],
                expires_at=r[8],
                conflicts_with_id=r[9]
            )
            vec = np.frombuffer(r[10], dtype=np.float32)
            candidate_records.append(rec)
            vectors.append(vec)

        matrix = np.vstack(vectors)
        # Assuming vectors and query_vector are L2 normalized
        similarities = np.dot(matrix, query_vector)

        # Top-K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append((candidate_records[idx], float(similarities[idx])))

        return results

    def count(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM memories")
            return cursor.fetchone()[0]
