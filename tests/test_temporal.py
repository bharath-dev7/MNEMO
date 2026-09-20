"""
Unit tests for Temporal Validity Manager (engine/temporal.py).
"""

from engine.temporal import TemporalManager
from engine.models import MemoryRecordV1, MemoryType, MemoryStatus, QueryType

def test_temporal_validity_extraction():
    tm = TemporalManager(default_temporal_duration_days=2)
    v_from, v_until = tm.extract_validity(
        content="Staying in Seattle",
        created_at="2026-05-01T10:00:00Z",
        is_temporary=True
    )
    assert v_from == "2026-05-01T10:00:00Z"
    assert v_until == "2026-05-03T10:00:00Z"

def test_temporal_expiration_detection():
    tm = TemporalManager()
    # Expired case
    assert tm.is_expired(valid_until="2026-05-02T10:00:00Z", reference_time="2026-05-03T10:00:00Z") is True
    # Still valid case
    assert tm.is_expired(valid_until="2026-05-05T10:00:00Z", reference_time="2026-05-03T10:00:00Z") is False

def test_temporal_scoring_factor():
    tm = TemporalManager()
    mem = MemoryRecordV1(
        id="mem_temp_1",
        content="Temporary hotel stay",
        created_at="2026-05-01T10:00:00Z",
        valid_until="2026-05-02T10:00:00Z",
        status=MemoryStatus.EXPIRED
    )

    # For CURRENT query, expired memory factor is near-zero
    curr_factor = tm.calculate_temporal_score_factor(mem, QueryType.CURRENT, reference_time="2026-05-03T10:00:00Z")
    assert curr_factor <= 0.05

    # For HISTORICAL query, expired memory retains full validity
    hist_factor = tm.calculate_temporal_score_factor(mem, QueryType.HISTORICAL, reference_time="2026-05-03T10:00:00Z")
    assert hist_factor >= 0.9
