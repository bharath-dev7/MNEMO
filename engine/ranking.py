"""
Transparent Retrieval Scoring and Ranking for LOCMEM V1.
Implements the multi-factor scoring function and breakdown telemetry.
"""

from typing import Dict, Tuple, Optional
from engine.models import MemoryRecordV1, QueryType, MemoryStatus
from engine.config import (
    STATE_WEIGHTS,
    HISTORICAL_STATE_WEIGHTS,
    WEIGHT_SIMILARITY,
    WEIGHT_RELEVANCE
)
from engine.temporal import TemporalManager

class MemoryRanker:
    """
    Computes explainable, multi-factor scores for candidate memories.
    """
    def __init__(self, temporal_manager: Optional[TemporalManager] = None):
        self.temporal_manager = temporal_manager or TemporalManager()

    def score(
        self,
        memory: MemoryRecordV1,
        cosine_similarity: float,
        query_type: QueryType,
        reference_time: Optional[str] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        Computes the final ranking score and returns the factor breakdown.
        final_score = sim * state_weight * temporal_weight * confidence * importance_weight
        """
        sim_factor = max(0.0, cosine_similarity) * WEIGHT_SIMILARITY

        # State weight
        status_key = memory.status.value if hasattr(memory.status, "value") else str(memory.status)
        if query_type == QueryType.HISTORICAL:
            state_weight = HISTORICAL_STATE_WEIGHTS.get(status_key, 0.5)
        else:
            state_weight = STATE_WEIGHTS.get(status_key, 0.0)

        # Temporal weight
        temporal_factor = self.temporal_manager.calculate_temporal_score_factor(
            memory,
            query_type,
            reference_time=reference_time
        )

        # Confidence weight: attenuate unverified hearsay (< 0.50) quadratically
        if memory.confidence < 0.50:
            confidence_factor = memory.confidence ** 2
        else:
            confidence_factor = memory.confidence

        # Importance weight: mapped from [0..1] to [0.5..1.0]
        importance_factor = 0.5 + (0.5 * memory.importance)

        final_score = (
            sim_factor
            * state_weight
            * temporal_factor
            * confidence_factor
            * importance_factor
        )

        breakdown = {
            "similarity": round(float(sim_factor), 4),
            "state_weight": round(float(state_weight), 4),
            "temporal_factor": round(float(temporal_factor), 4),
            "confidence_factor": round(float(confidence_factor), 4),
            "importance_factor": round(float(importance_factor), 4),
            "final_score": round(float(final_score), 4)
        }

        return final_score, breakdown
