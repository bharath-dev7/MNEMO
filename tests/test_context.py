"""
Unit tests for Context Builder (engine/agent.py).
"""

from engine.agent import MemoryContextBuilder
from engine.models import MemoryRecordV1, MemoryStatus

def test_context_builder_compact_formatting():
    mems = [
        MemoryRecordV1(
            id="mem_1",
            content="User prefers Python for backends.",
            created_at="2026-02-01T10:00:00Z",
            status=MemoryStatus.ACTIVE
        ),
        MemoryRecordV1(
            id="mem_2",
            content="User uses PostgreSQL for database.",
            created_at="2026-02-05T10:00:00Z",
            status=MemoryStatus.ACTIVE
        )
    ]

    ctx = MemoryContextBuilder.build_context(mems)
    assert "User prefers Python" in ctx
    assert "User uses PostgreSQL" in ctx
    assert "[2026-02-01]" in ctx

def test_context_builder_empty():
    ctx = MemoryContextBuilder.build_context([])
    assert "No relevant active memories" in ctx
