"""
Integration tests covering all core failure modes and end-to-end scenarios (Section 22).
"""

from pathlib import Path
from engine.manager import MemoryManager
from engine.agent import IntelligentMemoryAgent
from engine.models import MemoryStatus
from mnemo.embeddings import LocalDeterministicEmbedder

def setup_test_engine(tmp_path: Path):
    db_path = tmp_path / "integration_test.db"
    embedder = LocalDeterministicEmbedder()
    # Fit embedder on small representative sample
    embedder.fit([
        "My primary operating system is Windows 11 Pro.",
        "I completely formatted my drive and switched entirely to Arch Linux as my daily OS.",
        "I prefer Java for backend development.",
        "I prefer Python for backend development.",
        "I am staying at the Grand Hyatt downtown until Thursday evening.",
        "Where am I staying right now?",
        "What operating system do I use?",
        "What is Python?",
        "I never drink coffee.",
        "Actually, I drink two cups of dark roast coffee every morning."
    ])
    manager = MemoryManager(db_path=db_path, embedder=embedder)
    agent = IntelligentMemoryAgent(manager=manager)
    return manager, agent

def test_scenario_windows_to_linux_mutation(tmp_path: Path):
    manager, agent = setup_test_engine(tmp_path)

    # Ingest old fact
    m1 = manager.ingest(
        content="My primary operating system is Windows 11 Pro.",
        timestamp="2026-01-10T10:00:00Z",
        fact_key="user_os"
    )
    assert m1.status == MemoryStatus.ACTIVE

    # Ingest new mutating fact
    m2 = manager.ingest(
        content="I completely formatted my drive and switched entirely to Arch Linux as my daily OS.",
        timestamp="2026-05-10T10:00:00Z",
        fact_key="user_os"
    )

    # Verify old is superseded and new is active
    m1_reloaded = manager.get_memory(m1.id)
    assert m1_reloaded.status == MemoryStatus.SUPERSEDED
    assert m1_reloaded.superseded_by == m2.id
    assert m2.supersedes == m1.id

    # Query current OS
    res = agent.answer_query("What operating system do I use right now?")
    assert m2.id in res["retrieved_ids"]
    assert m1.id not in res["retrieved_ids"]
    assert "Arch Linux" in res["generated_answer"]
    assert "Windows" not in res["generated_answer"]

def test_scenario_temporal_fact_expiration(tmp_path: Path):
    manager, agent = setup_test_engine(tmp_path)

    # Ingest ephemeral hotel stay with expiration
    m_temp = manager.ingest(
        content="I am staying at the Grand Hyatt downtown until Thursday evening.",
        timestamp="2026-02-01T10:00:00Z",
        explicit_expires_at="2026-02-02T10:00:00Z"
    )

    # Query at a reference time AFTER expiration
    res = agent.answer_query(
        "What hotel am I currently staying at right now?",
        reference_time="2026-02-15T10:00:00Z"
    )
    # Expired memory must NOT be recalled for current query!
    assert m_temp.id not in res["retrieved_ids"]
    assert "Grand Hyatt" not in res["generated_answer"]

def test_scenario_conflicting_facts_resolution(tmp_path: Path):
    manager, agent = setup_test_engine(tmp_path)

    m_hate = manager.ingest(
        content="I never drink coffee because caffeine gives me anxiety.",
        timestamp="2026-01-05T10:00:00Z"
    )
    m_love = manager.ingest(
        content="Actually, I drink two cups of dark roast coffee every morning.",
        timestamp="2026-03-01T10:00:00Z"
    )

    # Ingesting the corrective statement should supersede the earlier stance
    m_hate_reloaded = manager.get_memory(m_hate.id)
    assert m_hate_reloaded.status == MemoryStatus.SUPERSEDED

    # Query current habit
    res = agent.answer_query("What are my habits regarding coffee?")
    # Both contradictory memories must NOT be simultaneously recalled
    assert not (m_hate.id in res["retrieved_ids"] and m_love.id in res["retrieved_ids"])
    assert m_love.id in res["retrieved_ids"]

def test_scenario_irrelevant_question_no_memory(tmp_path: Path):
    manager, agent = setup_test_engine(tmp_path)

    # General question should require 0 memory tokens
    res = agent.answer_query("What is Python?")
    assert res["is_no_memory_required"] is True
    assert len(res["retrieved_ids"]) == 0
    assert res["retrieved_tokens"] == 0
