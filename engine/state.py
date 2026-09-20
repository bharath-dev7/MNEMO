"""
State Management and Supersession Engine for LOCMEM V1.
Maintains lifecycle status transitions and auditability without destructive overwrites.
"""

import re
from typing import List, Optional, Tuple
from engine.models import MemoryRecordV1, MemoryStatus
from engine.store import SQLiteMemoryStore

# Mutation phrases indicating replacement of prior state
MUTATION_PHRASES = [
    r"\bswitched (to|from)\b",
    r"\bmigrated (all my|from|to)\b",
    r"\bcancelled .+ and joined\b",
    r"\breplaced the\b",
    r"\bupgraded (my|to)\b",
    r"\bno longer\b",
    r"\bstopped using\b",
    r"\bchanged all my\b",
    r"\bofficially adopted\b",
    r"\bcompleted the upgrade of\b",
    r"\bnow use\b"
]

class StateManager:
    """
    Coordinates status transitions and maintains historical supersession graphs.
    """
    def __init__(self):
        self.mutation_regex = re.compile("|".join(MUTATION_PHRASES), re.IGNORECASE)

    def detect_supersession_target(
        self,
        new_memory: MemoryRecordV1,
        active_candidates: List[MemoryRecordV1],
        explicit_supersedes_id: Optional[str] = None
    ) -> Optional[MemoryRecordV1]:
        """
        Identifies whether new_memory updates or supersedes an active existing memory.
        """
        # Confidence safeguard: weak hearsay cannot invalidate established high-confidence facts
        def is_confidence_compatible(target: MemoryRecordV1) -> bool:
            if target.confidence >= 0.80 and new_memory.confidence < 0.50:
                return False
            return True

        # 1. Explicit supersedes ID
        if explicit_supersedes_id:
            for cand in active_candidates:
                if cand.id == explicit_supersedes_id:
                    return cand

        # 2. Matching fact_key (e.g. user_os, credit_card, employer)
        if new_memory.fact_key:
            for cand in active_candidates:
                if cand.fact_key == new_memory.fact_key and cand.id != new_memory.id:
                    if is_confidence_compatible(cand):
                        return cand

        # 3. Semantic / syntactic replacement indicator
        if self.mutation_regex.search(new_memory.content):
            for cand in active_candidates:
                if cand.id == new_memory.id:
                    continue
                if not is_confidence_compatible(cand):
                    continue
                # If candidate shares significant keywords (e.g., both talk about shell, gym, TV, credit card)
                words_new = set(re.findall(r"\w+", new_memory.content.lower()))
                words_cand = set(re.findall(r"\w+", cand.content.lower()))
                common = words_new.intersection(words_cand)
                # Ignore generic stop words
                meaningful_common = {w for w in common if len(w) > 3 and w not in {"with", "that", "this", "from", "have", "been"}}
                if len(meaningful_common) >= 2:
                    return cand

        return None

    def execute_supersession(
        self,
        old_memory: MemoryRecordV1,
        new_memory: MemoryRecordV1,
        store: SQLiteMemoryStore
    ):
        """
        Transitions old_memory to SUPERSEDED and establishes bidirectional links.
        Historical record is preserved.
        """
        old_memory.status = MemoryStatus.SUPERSEDED
        old_memory.superseded_by = new_memory.id

        new_memory.status = MemoryStatus.ACTIVE
        new_memory.supersedes = old_memory.id

        store.upsert_memory(old_memory)
        store.upsert_memory(new_memory)
