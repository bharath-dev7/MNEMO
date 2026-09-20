"""
Unit tests for Memory Ranking and Transparent Scoring (engine/ranking.py).
"""

from engine.ranking import MemoryRanker
from engine.models import MemoryRecordV1, MemoryStatus, QueryType

def test_ranking_active_vs_superseded():
    ranker = MemoryRanker()
    mem_act = MemoryRecordV1(
        id="mem_act",
        content="Active preference",
        created_at="2026-01-01T00:00:00Z",
        status=MemoryStatus.ACTIVE,
        confidence=1.0,
        importance=0.8
    )
    mem_sup = MemoryRecordV1(
        id="mem_sup",
        content="Superseded preference",
        created_at="2026-01-01T00:00:00Z",
        status=MemoryStatus.SUPERSEDED,
        confidence=1.0,
        importance=0.8
    )

    score_act, bk_act = ranker.score(mem_act, cosine_similarity=0.85, query_type=QueryType.CURRENT)
    score_sup, bk_sup = ranker.score(mem_sup, cosine_similarity=0.85, query_type=QueryType.CURRENT)

    assert score_act > score_sup
    assert bk_act["state_weight"] == 1.0
    assert bk_sup["state_weight"] < 0.1

def test_ranking_historical_query_allows_superseded():
    ranker = MemoryRanker()
    mem_sup = MemoryRecordV1(
        id="mem_sup",
        content="Old OS was Windows",
        created_at="2026-01-01T00:00:00Z",
        status=MemoryStatus.SUPERSEDED,
        confidence=1.0,
        importance=0.8
    )

    score_hist, bk_hist = ranker.score(mem_sup, cosine_similarity=0.85, query_type=QueryType.HISTORICAL)
    assert bk_hist["state_weight"] >= 0.9
    assert score_hist > 0.5
