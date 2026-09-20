"""
Unit tests for Conflict Detection and Resolution (engine/conflict.py).
"""

from engine.conflict import ConflictDetector
from engine.models import MemoryRecordV1, MemoryStatus

def test_detect_polarity_conflict():
    cd = ConflictDetector()
    text_a = "I never drink coffee because caffeine gives me anxiety."
    text_b = "Actually, I have been drinking two cups of dark roast coffee every morning this week."
    assert cd.detect_polarity_conflict(text_a, text_b) is True

def test_resolve_conflict_with_correction():
    cd = ConflictDetector()
    old_mem = MemoryRecordV1(
        id="mem_conf_a",
        content="I never drink coffee because caffeine gives me anxiety.",
        created_at="2026-01-10T10:00:00Z",
        status=MemoryStatus.ACTIVE
    )
    new_mem = MemoryRecordV1(
        id="mem_conf_b",
        content="Actually, I have been drinking two cups of dark roast coffee every morning this week.",
        created_at="2026-02-15T10:00:00Z",
        status=MemoryStatus.ACTIVE
    )

    res = cd.resolve_conflict(new_mem, [old_mem])
    assert res.has_conflict is True
    assert res.resolution_type == "SUPERSEDES"
    assert res.winner_id == "mem_conf_b"
    assert res.loser_id == "mem_conf_a"

def test_non_conflicting_statements():
    cd = ConflictDetector()
    mem_a = MemoryRecordV1(
        id="mem_a",
        content="My favorite programming language is Python.",
        created_at="2026-01-10T10:00:00Z",
        status=MemoryStatus.ACTIVE
    )
    mem_b = MemoryRecordV1(
        id="mem_b",
        content="I also enjoy writing Rust for systems tools.",
        created_at="2026-02-10T10:00:00Z",
        status=MemoryStatus.ACTIVE
    )

    res = cd.resolve_conflict(mem_b, [mem_a])
    assert res.has_conflict is False
