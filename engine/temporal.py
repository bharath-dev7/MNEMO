"""
Temporal Validity Manager for LOCMEM V1.
Handles validity windows (valid_from, valid_until), expiration evaluation,
and query-dependent temporal weighting (CURRENT vs HISTORICAL).
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple
from engine.models import MemoryRecordV1, QueryType, MemoryStatus

class TemporalManager:
    """
    Evaluates temporal validity and manages lifecycle transitions (ACTIVE -> EXPIRED).
    """
    def __init__(self, default_temporal_duration_days: int = 1):
        self.default_temporal_duration_days = default_temporal_duration_days

    @staticmethod
    def parse_iso(ts_str: str) -> datetime:
        """Parses an ISO-8601 timestamp safely."""
        clean = ts_str.replace("Z", "+00:00")
        return datetime.fromisoformat(clean)

    def extract_validity(
        self,
        content: str,
        created_at: str,
        explicit_expires_at: Optional[str] = None,
        is_temporary: bool = False
    ) -> Tuple[str, Optional[str]]:
        """
        Determines valid_from and valid_until for a memory.
        """
        valid_from = created_at

        if explicit_expires_at:
            return valid_from, explicit_expires_at

        if not is_temporary:
            return valid_from, None

        # If temporary and no explicit expiration timestamp, default to 1 day
        try:
            dt = self.parse_iso(created_at)
            exp_dt = dt + timedelta(days=self.default_temporal_duration_days)
            return valid_from, exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            return valid_from, None

    def is_expired(self, valid_until: Optional[str], reference_time: Optional[str] = None) -> bool:
        """
        Returns True if valid_until is prior to the reference_time.
        """
        if not valid_until:
            return False

        try:
            exp_dt = self.parse_iso(valid_until)
            if reference_time:
                ref_dt = self.parse_iso(reference_time)
            else:
                ref_dt = datetime.now(timezone.utc)
            return ref_dt >= exp_dt
        except Exception:
            return False

    def evaluate_memory_temporal_state(
        self,
        memory: MemoryRecordV1,
        reference_time: Optional[str] = None
    ) -> MemoryStatus:
        """
        Checks if an active memory has passed its expiration window.
        """
        if memory.status == MemoryStatus.ACTIVE and memory.valid_until:
            if self.is_expired(memory.valid_until, reference_time):
                return MemoryStatus.EXPIRED
        return memory.status

    def calculate_temporal_score_factor(
        self,
        memory: MemoryRecordV1,
        query_type: QueryType,
        reference_time: Optional[str] = None
    ) -> float:
        """
        Calculates the temporal weighting multiplier.
        For CURRENT queries, expired memories receive near-zero weight.
        For HISTORICAL queries, expired memories retain full weight.
        """
        is_exp = (memory.status == MemoryStatus.EXPIRED) or self.is_expired(memory.valid_until, reference_time)

        if query_type == QueryType.HISTORICAL:
            # Historical queries intentionally seek past/superseded/expired information
            return 1.0 if is_exp else 0.85

        # For CURRENT queries:
        if is_exp:
            return 0.01  # Heavily suppress expired facts
        return 1.0
