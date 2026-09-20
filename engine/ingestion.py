"""
Memory Ingestion Pipeline for LOCMEM V1.
Implements the 7-stage pipeline: Normalize -> Classify -> Gate -> Search Related ->
Detect Update/Conflict -> Resolve State -> Store.
"""

import uuid
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone

from engine.models import MemoryRecordV1, MemoryStatus, MemoryType, GateAction, GateDecision
from engine.store import SQLiteMemoryStore
from engine.gating import MemoryGate
from engine.temporal import TemporalManager
from engine.state import StateManager
from engine.conflict import ConflictDetector

class IngestionPipeline:
    def __init__(
        self,
        store: SQLiteMemoryStore,
        embedder: Any,
        gate: Optional[MemoryGate] = None,
        temporal_manager: Optional[TemporalManager] = None,
        state_manager: Optional[StateManager] = None,
        conflict_detector: Optional[ConflictDetector] = None,
        enable_gate: bool = True,
        enable_temporal: bool = True,
        enable_updates: bool = True,
        enable_conflicts: bool = True
    ):
        self.store = store
        self.embedder = embedder
        self.gate = gate or MemoryGate()
        self.temporal_manager = temporal_manager or TemporalManager()
        self.state_manager = state_manager or StateManager()
        self.conflict_detector = conflict_detector or ConflictDetector()
        self.enable_gate = enable_gate
        self.enable_temporal = enable_temporal
        self.enable_updates = enable_updates
        self.enable_conflicts = enable_conflicts

    @staticmethod
    def normalize_text(text: str) -> str:
        """Sanitizes and normalizes whitespace."""
        return " ".join(text.strip().split())

    def ingest_record(
        self,
        content: str,
        timestamp: Optional[str] = None,
        record_id: Optional[str] = None,
        declared_category: Optional[str] = None,
        fact_key: Optional[str] = None,
        explicit_supersedes_id: Optional[str] = None,
        explicit_expires_at: Optional[str] = None,
        explicit_conflicts_with_id: Optional[str] = None,
        session_id: Optional[int] = None,
        source: str = "conversation",
        confidence: Optional[float] = None,
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None
    ) -> MemoryRecordV1:
        """
        Processes a single unit of information through the complete ingestion pipeline.
        """
        # Step 1: Normalize
        normalized_content = self.normalize_text(content)
        created_at = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        mem_id = record_id or f"mem_{uuid.uuid4().hex[:8]}"

        # Step 2 & 3: Classify & Memory-Worthiness Gate
        if self.enable_gate:
            gate_decision: GateDecision = self.gate.evaluate(normalized_content, declared_category=declared_category)
        else:
            gate_decision = GateDecision(
                decision=GateAction.KEEP,
                reason="Gate disabled (ablation)",
                importance=0.5,
                confidence=1.0,
                memory_type=MemoryType.STABLE_FACT
            )

        # Step 4: Temporal Validity Resolution
        if valid_from is not None or valid_until is not None:
            resolved_valid_from = valid_from or created_at
            resolved_valid_until = valid_until or explicit_expires_at
            is_temporary = resolved_valid_until is not None
        elif self.enable_temporal:
            is_temporary = (gate_decision.decision == GateAction.TEMPORARY) or (declared_category == "TEMPORAL")
            resolved_valid_from, resolved_valid_until = self.temporal_manager.extract_validity(
                normalized_content,
                created_at,
                explicit_expires_at=explicit_expires_at,
                is_temporary=is_temporary
            )
        else:
            is_temporary = False
            resolved_valid_from, resolved_valid_until = created_at, None

        # Initial Status
        if gate_decision.decision == GateAction.DISCARD:
            # Noise records are kept in ARCHIVED state for auditability but completely ignored in active search
            initial_status = MemoryStatus.ARCHIVED
        elif is_temporary and self.temporal_manager.is_expired(resolved_valid_until, created_at):
            initial_status = MemoryStatus.EXPIRED
        else:
            initial_status = MemoryStatus.ACTIVE

        # Step 5: Embed
        emb_vector = self.embedder.embed_text(normalized_content)
        emb_bytes = emb_vector.tobytes()

        new_mem = MemoryRecordV1(
            id=mem_id,
            content=normalized_content,
            memory_type=gate_decision.memory_type,
            source=source,
            created_at=created_at,
            valid_from=resolved_valid_from,
            valid_until=resolved_valid_until,
            status=initial_status,
            confidence=confidence if confidence is not None else gate_decision.confidence,
            importance=gate_decision.importance,
            embedding=emb_bytes,
            related_memory_ids=[],
            supersedes=None,
            superseded_by=None,
            conflicts_with=[],
            fact_key=fact_key,
            metadata={
                "session_id": session_id,
                "gate_reason": gate_decision.reason,
                "gate_decision": gate_decision.decision.value
            }
        )

        # If discarded as noise, persist as ARCHIVED and return
        if initial_status == MemoryStatus.ARCHIVED:
            self.store.upsert_memory(new_mem)
            return new_mem

        # Step 6: Search Related Active Memories for Update or Conflict via Targeted Index Lookups
        active_candidates: List[MemoryRecordV1] = []
        if fact_key:
            active_candidates.extend(self.store.find_by_fact_key(fact_key, status_filter=["ACTIVE", "CONFLICTED"]))
        if explicit_supersedes_id:
            m_exp = self.store.get_memory(explicit_supersedes_id)
            if m_exp and m_exp.id not in [c.id for c in active_candidates]:
                active_candidates.append(m_exp)
        if explicit_conflicts_with_id:
            m_cnf = self.store.get_memory(explicit_conflicts_with_id)
            if m_cnf and m_cnf.id not in [c.id for c in active_candidates]:
                active_candidates.append(m_cnf)

        # If no candidates found by exact keys, retrieve top-5 candidates via vector search
        if not active_candidates:
            top_vec_candidates = self.store.search_candidates(emb_vector, top_k=5, status_filter=["ACTIVE", "CONFLICTED"])
            active_candidates = [cand for cand, sim in top_vec_candidates if sim >= 0.15]

        # Check Conflict First
        if self.enable_conflicts:
            conflict_res = self.conflict_detector.resolve_conflict(
                new_mem,
                active_candidates,
                explicit_conflict_id=explicit_conflicts_with_id
            )

            if conflict_res.has_conflict:
                if conflict_res.resolution_type == "SUPERSEDES" and conflict_res.loser_id:
                    old_mem = self.store.get_memory(conflict_res.loser_id)
                    if old_mem:
                        self.state_manager.execute_supersession(old_mem, new_mem, self.store)
                        self.store.add_conflict_link(new_mem.id, conflict_res.loser_id)
                elif conflict_res.resolution_type == "CONFLICTED":
                    new_mem.status = MemoryStatus.CONFLICTED
                    if conflict_res.loser_id:
                        self.store.add_conflict_link(new_mem.id, conflict_res.loser_id)
                    elif explicit_conflicts_with_id:
                        self.store.add_conflict_link(new_mem.id, explicit_conflicts_with_id)

        # Check Update / Supersession
        if self.enable_updates and not new_mem.supersedes:
            target_old = self.state_manager.detect_supersession_target(
                new_mem,
                active_candidates,
                explicit_supersedes_id=explicit_supersedes_id
            )
            if target_old:
                self.state_manager.execute_supersession(target_old, new_mem, self.store)

        # Check Multi-hop correlation
        # If both memories share base fact_key prefix (e.g. grpc_component_0_part1 & grpc_component_0_part2)
        if fact_key and "_part" in fact_key:
            base_key = fact_key.split("_part")[0]
            existing_related = self.store.find_by_fact_key(f"{base_key}_part1") + self.store.find_by_fact_key(f"{base_key}_part2")
            for r in existing_related:
                if r.id != new_mem.id and r.id not in new_mem.related_memory_ids:
                    new_mem.related_memory_ids.append(r.id)
                    self.store.add_related_link(new_mem.id, r.id)

        # Step 7: Store
        self.store.upsert_memory(new_mem)
        return new_mem
