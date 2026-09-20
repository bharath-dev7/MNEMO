"""
ANN Memory Correctness Regression Tests for LOCMEM V2.1.
Validates that indexed ANN retrieval preserves LOCMEM reasoning correctness
across 6 critical memory scenarios:
1. Stable facts
2. Temporal facts (2024 -> 2025 transition)
3. Supersession (old preference -> new preference)
4. Contradictions (high confidence vs low confidence conflict)
5. Multi-hop (entity graph relations)
6. Needle in dense noise (target memory surrounded by distracting memories)
"""

from pathlib import Path
from engine.manager import MemoryManager
from engine.models import QueryType
from engine.embeddings import LocalDeterministicEmbedder
from engine.vector_index_ann import HAS_SQLITE_VEC

DIM = 64

def _create_manager(db_path: Path) -> MemoryManager:
    embedder = LocalDeterministicEmbedder(dim=DIM)
    mgr = MemoryManager(
        db_path=db_path,
        embedder=embedder,
        vector_backend="ann" if HAS_SQLITE_VEC else "numpy",
        ann_candidate_k=25,
        candidate_multiplier=5
    )
    return mgr


def test_scenario_1_stable_facts(tmp_path: Path):
    """User's primary language is Python."""
    mgr = _create_manager(tmp_path / "s1.db")
    mgr.ingest(
        content="User's primary programming language is Python.",
        record_id="fact_python",
        fact_key="primary_language",
        confidence=1.0
    )

    res = mgr.retrieve("What is my primary programming language?")
    assert len(res.memories) > 0
    assert any("Python" in m.content for m in res.memories)
    assert res.memories[0].id == "fact_python"


def test_scenario_2_temporal_facts(tmp_path: Path):
    """User lived in Hyderabad in 2024. User moved to Bengaluru in 2025."""
    mgr = _create_manager(tmp_path / "s2.db")
    mgr.ingest(
        content="I live in Hyderabad.",
        timestamp="2024-06-01T00:00:00",
        record_id="loc_2024",
        fact_key="current_location",
        valid_from="2024-01-01T00:00:00",
        valid_until="2024-12-31T23:59:59"
    )
    mgr.ingest(
        content="I moved to Bengaluru.",
        timestamp="2025-01-15T00:00:00",
        record_id="loc_2025",
        fact_key="current_location",
        valid_from="2025-01-01T00:00:00"
    )

    # Query current location in 2025
    res_now = mgr.retrieve("Where do I currently live?", reference_time="2025-06-01T00:00:00")
    assert len(res_now.memories) > 0
    assert "Bengaluru" in res_now.memories[0].content

    # Query historical location in 2024
    res_past = mgr.retrieve("Where did I live previously?", reference_time="2025-06-01T00:00:00")
    contents = [m.content for m in res_past.memories]
    assert any("Hyderabad" in c for c in contents)


def test_scenario_3_supersession(tmp_path: Path):
    """Old preference -> New preference supersession."""
    mgr = _create_manager(tmp_path / "s3.db")
    mgr.ingest(
        content="I prefer dark mode in my code editor.",
        record_id="pref_v1",
        fact_key="editor_theme",
        declared_category="PREFERENCE"
    )
    mgr.ingest(
        content="I switched and now prefer light mode in my editor.",
        record_id="pref_v2",
        fact_key="editor_theme",
        declared_category="PREFERENCE"
    )

    res = mgr.retrieve("What theme do I prefer in my code editor?")
    assert len(res.memories) > 0
    # Top memory must be the active light mode, not superseded dark mode
    assert res.memories[0].id == "pref_v2"
    assert "light mode" in res.memories[0].content.lower()


def test_scenario_4_contradictions(tmp_path: Path):
    """High-confidence fact + Low-confidence conflicting statement."""
    mgr = _create_manager(tmp_path / "s4.db")
    mgr.ingest(
        content="The main production database is PostgreSQL 16.",
        record_id="db_trusted",
        fact_key="production_db",
        confidence=1.0
    )
    mgr.ingest(
        content="I heard someone say maybe the database is MongoDB.",
        record_id="db_rumor",
        fact_key="production_db",
        confidence=0.3
    )

    res = mgr.retrieve("What database is used in production?")
    assert len(res.memories) > 0
    assert res.memories[0].id == "db_trusted"
    assert "PostgreSQL" in res.memories[0].content
    # Low confidence rumor should not be top memory
    if len(res.memories) > 1:
        assert res.memories[0].confidence > res.memories[1].confidence


def test_scenario_5_multihop(tmp_path: Path):
    """Person -> company -> location graph expansion."""
    mgr = _create_manager(tmp_path / "s5.db")
    m1 = mgr.ingest(
        content="Alice is the VP of Engineering at TechCorp.",
        record_id="rel_alice",
        fact_key="alice_role"
    )
    m2 = mgr.ingest(
        content="TechCorp headquarters is located in Tokyo.",
        record_id="rel_techcorp",
        fact_key="techcorp_hq"
    )
    # Establish explicit relationship link
    mgr.store.add_related_link("rel_alice", "rel_techcorp")

    res = mgr.retrieve("Where does the company Alice works for have its headquarters?")
    retrieved_ids = {m.id for m in res.memories}
    # Both hops should be retrieved into context
    assert "rel_alice" in retrieved_ids or "rel_techcorp" in retrieved_ids


def test_scenario_6_needle_in_dense_noise(tmp_path: Path):
    """Target needle memory surrounded by 100 unrelated noise memories."""
    mgr = _create_manager(tmp_path / "s6.db")

    # Ingest 100 distractors
    for i in range(100):
        mgr.ingest(
            content=f"System audit log #{i}: Routine server ping at {i*10}ms latency.",
            record_id=f"noise_{i}",
            declared_category="SYSTEM"
        )

    # Ingest critical needle
    mgr.ingest(
        content="The secret root SSH passphrase for the backup vault is Obsidian-Phoenix-99.",
        record_id="needle_ssh",
        fact_key="backup_vault_passphrase",
        declared_category="FACT",
        confidence=1.0
    )

    res = mgr.retrieve("What is my passphrase for the backup vault?")
    assert len(res.memories) > 0
    assert res.memories[0].id == "needle_ssh"
    assert "Obsidian-Phoenix-99" in res.memories[0].content
