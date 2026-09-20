# LOCMEM V2.1 Architecture — Pluggable Indexed Vector Retrieval

## 1. Overview

**Local Memory Engine V2.1 (LOCMEM V2.1)** introduces a pluggable, modular vector index architecture that decouples approximate nearest neighbor (ANN) vector candidate search from LOCMEM's core epistemic reasoning and memory lifecycle layers.

```
                    ┌───────────────────┐
                    │      Query        │
                    └─────────┬─────────┘
                              ↓
                    ┌───────────────────┐
                    │ Query Embedding   │
                    └─────────┬─────────┘
                              ↓
                    ┌───────────────────┐
                    │  Vector Index     │
                    │ NumPy / ANN       │
                    └─────────┬─────────┘
                              ↓
                    Candidate Memory IDs
                              ↓
                    ┌───────────────────┐
                    │ SQLite Hydration  │
                    └─────────┬─────────┘
                              ↓
              ┌──────────────────────────────┐
              │ LOCMEM Reasoning Layer       │
              │                              │
              │ Temporal State               │
              │ Supersession                 │
              │ Confidence                   │
              │ Conflict Detection           │
              │ Ranking                      │
              └──────────────┬───────────────┘
                             ↓
                       Final Context
                             ↓
                            LLM
```

---

## 2. Pluggable Vector Index Interface (`engine/vector_index.py`)

LOCMEM defines an abstract vector index interface `VectorIndex` that completely isolates the retrieval backend from the rest of the engine:

```python
class VectorIndex(ABC):
    def add(self, ids: List[str], vectors: np.ndarray) -> None: ...
    def remove(self, ids: List[str]) -> None: ...
    def search(self, query_vector: np.ndarray, k: int = 25) -> List[Tuple[str, float]]: ...
    def rebuild(self, ids: List[str], vectors: np.ndarray) -> None: ...
    def save(self, path: Optional[str] = None) -> None: ...
    def load(self, path: Optional[str] = None) -> None: ...
    def size(self) -> int: ...
```

### Supported Backends:
1. **`SqliteVecIndex` (`engine/vector_index_ann.py`)**:
   - Uses `sqlite-vec` extension (`vec0` virtual table) with cosine distance.
   - Executes vector candidate search in-process inside SQLite via C-accelerated SIMD instructions.
   - Persists state directly inside the SQLite database with zero external index files.
   - Features streaming chunked self-healing rebuild (`rebuild_from_sqlite_table`).
2. **`NumPyVectorIndex` (`engine/vector_index_numpy.py`)**:
   - In-memory contiguous normalized float32 matrix with BLAS dot-product search.
   - Kept as an exact baseline reference, deterministic testing backend, and zero-dependency fallback.

---

## 3. Separation of Candidate Retrieval From Memory Reasoning

A core architectural principle of LOCMEM V2.1 is that **the vector index only retrieves candidates**:
> "Which memory vectors are approximately closest to this query vector?"

The vector index **never** decides:
- Whether a memory is currently active, expired, or superseded.
- Whether a memory is trustworthy or unverified.
- Whether two memories contradict each other.
- Which memories enter the final prompt context.

All memory authority remains strictly within SQLite and LOCMEM's reasoning layers.

---

## 4. Candidate Oversampling Pipeline

Because ANN index search is approximate, retrieving only the final top-$K$ (e.g. $K=5$) directly from the index could inadvertently drop valid memories before lifecycle filtering. 

LOCMEM V2.1 implements configurable **candidate oversampling**:
```python
candidate_k = max(self.ann_candidate_k, top_k * self.candidate_multiplier)
```
Default parameters:
- `top_k` (final LLM context): 5
- `ann_candidate_k`: 25
- `candidate_multiplier`: 5 (e.g. $5 \times 5 = 25$ candidates)

### Pipeline Flow:
1. **Vector Search**: Query `VectorIndex.search(q, k=25)` retrieves top 25 candidate IDs.
2. **Post-Filter SQLite Hydration**: Fetches ONLY the matching 25 rows from SQLite by primary key.
3. **Lexical Entity Search**: Checks B-tree indexed `fact_key` for direct entity matches without full-table scans.
4. **Relational Expansion**: Follows `related_memory_ids` and supersession pointer graphs.
5. **Epistemic Scoring & Lifecycle Filtering**:
   - Suppresses expired and superseded memories for `CURRENT` queries.
   - Adjusts scores based on temporal freshness, confidence, and importance.
   - Resolves conflicts between contradictory claims.
6. **Diversity & Threshold Pruning**: Truncates to final top-$K$ for LLM context generation.

---

## 5. Crash Recovery and Self-Healing

LOCMEM guarantees zero data loss and persistent consistency:
- If an existing SQLite database is loaded but the `vec_memories` virtual table is missing or corrupted, the store automatically detects the missing index (`size() == 0` while `count() > 0`) and triggers `rebuild_vector_index()` transparently.
- Memory mutations and deletions are synchronized bi-directionally between SQLite tables and the vector index.
