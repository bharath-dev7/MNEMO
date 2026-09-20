"""
Unit tests for VectorIndex abstraction, NumPyVectorIndex, and SqliteVecIndex.
Validates conformance, insertion, search, duplicate IDs, removal, and sizing.
"""

import numpy as np
from pathlib import Path
from engine.vector_index import get_vector_index
from engine.vector_index_numpy import NumPyVectorIndex
from engine.vector_index_ann import SqliteVecIndex, HAS_SQLITE_VEC

DIM = 64

def test_numpy_index_basic():
    idx = NumPyVectorIndex(dim=DIM)
    assert idx.size() == 0

    # Empty search
    q = np.random.randn(DIM).astype(np.float32)
    assert idx.search(q, k=5) == []

    # Add vectors
    vecs = np.random.randn(10, DIM).astype(np.float32)
    ids = [f"id_{i}" for i in range(10)]
    idx.add(ids, vecs)
    assert idx.size() == 10

    # Search
    results = idx.search(vecs[0], k=3)
    assert len(results) == 3
    # Top result should be id_0 with similarity close to 1.0
    assert results[0][0] == "id_0"
    assert np.isclose(results[0][1], 1.0, atol=1e-5)

    # Remove vector
    idx.remove(["id_0"])
    assert idx.size() == 9
    results_after = idx.search(vecs[0], k=3)
    retrieved_ids = [r[0] for r in results_after]
    assert "id_0" not in retrieved_ids

    # Duplicate ID update
    new_v = np.random.randn(1, DIM).astype(np.float32)
    idx.add(["id_1"], new_v)
    assert idx.size() == 9  # Replaced, not duplicated
    res_updated = idx.search(new_v[0], k=1)
    assert res_updated[0][0] == "id_1"
    assert np.isclose(res_updated[0][1], 1.0, atol=1e-5)


def test_sqlite_vec_index_basic(tmp_path: Path):
    if not HAS_SQLITE_VEC:
        return

    db_file = tmp_path / "vec_test.db"
    idx = SqliteVecIndex(db_path=str(db_file), dim=DIM)
    assert idx.size() == 0

    # Empty search
    q = np.random.randn(DIM).astype(np.float32)
    assert idx.search(q, k=5) == []

    # Add vectors
    vecs = np.random.randn(10, DIM).astype(np.float32)
    ids = [f"id_{i}" for i in range(10)]
    idx.add(ids, vecs)
    assert idx.size() == 10

    # Search
    results = idx.search(vecs[0], k=3)
    assert len(results) == 3
    assert results[0][0] == "id_0"
    assert np.isclose(results[0][1], 1.0, atol=1e-4)

    # Remove vector
    idx.remove(["id_0"])
    assert idx.size() == 9
    results_after = idx.search(vecs[0], k=3)
    retrieved_ids = [r[0] for r in results_after]
    assert "id_0" not in retrieved_ids

    # Duplicate ID update
    new_v = np.random.randn(1, DIM).astype(np.float32)
    idx.add(["id_1"], new_v)
    assert idx.size() == 9
    res_updated = idx.search(new_v[0], k=1)
    assert res_updated[0][0] == "id_1"
    assert np.isclose(res_updated[0][1], 1.0, atol=1e-4)


def test_factory_getter(tmp_path: Path):
    idx_numpy = get_vector_index("numpy", dim=DIM)
    assert isinstance(idx_numpy, NumPyVectorIndex)

    if HAS_SQLITE_VEC:
        idx_ann = get_vector_index("ann", dim=DIM, db_path=str(tmp_path / "factory.db"))
        assert isinstance(idx_ann, SqliteVecIndex)
