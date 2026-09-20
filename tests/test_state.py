"""
Unit tests for State Management & Supersession (engine/state.py).
"""

from pathlib import Path
from engine.state import StateManager
from engine.models import MemoryRecordV1, MemoryStatus, MemoryType
from engine.store import SQLiteMemoryStore

def test_supersession_execution(tmp_path: Path):
    db_path = tmp_path / "test_state.db"
    store = SQLiteMemoryStore(db_path=db_path)
    state_mgr = StateManager()

    old_mem = MemoryRecordV1(
        id="mem_old",
        content="User uses Windows 11",
        created_at="2026-01-10T10:00:00Z",
        status=MemoryStatus.ACTIVE,
        fact_key="user_os"
    )
    new_mem = MemoryRecordV1(
        id="mem_new",
        content="User switched to Arch Linux",
        created_at="2026-05-10T10:00:00Z",
        status=MemoryStatus.ACTIVE,
        fact_key="user_os"
    )

    store.upsert_memory(old_mem)
    store.upsert_memory(new_mem)

    state_mgr.execute_supersession(old_mem, new_mem, store)

    reloaded_old = store.get_memory("mem_old")
    reloaded_new = store.get_memory("mem_new")

    assert reloaded_old.status == MemoryStatus.SUPERSEDED
    assert reloaded_old.superseded_by == "mem_new"
    assert reloaded_new.status == MemoryStatus.ACTIVE
    assert reloaded_new.supersedes == "mem_old"

def test_detect_supersession_target():
    state_mgr = StateManager()
    active_mems = [
        MemoryRecordV1(
            id="mem_1",
            content="I work out at Planet Fitness three times a week.",
            created_at="2026-01-01T10:00:00Z",
            status=MemoryStatus.ACTIVE,
            fact_key="gym_membership"
        )
    ]

    new_mem = MemoryRecordV1(
        id="mem_2",
        content="I cancelled Planet Fitness and joined an Equinox gym near my office.",
        created_at="2026-03-01T10:00:00Z",
        status=MemoryStatus.ACTIVE,
        fact_key="gym_membership"
    )

    target = state_mgr.detect_supersession_target(new_mem, active_mems)
    assert target is not None
    assert target.id == "mem_1"
