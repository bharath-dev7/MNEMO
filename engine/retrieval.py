"""
Selective Retrieval Engine for LOCMEM V1.
Implements query classification, multi-factor filtering, contradiction suppression,
multi-hop expansion, threshold pruning, and provenance tracking.
"""

import re
import time
import numpy as np
from typing import List, Optional, Tuple, Dict, Any

from engine.models import (
    MemoryRecordV1,
    QueryType,
    MemoryStatus,
    RetrievalResult,
    RetrievalProvenance
)
from engine.store import SQLiteMemoryStore
from engine.ranking import MemoryRanker
from engine.config import (
    MIN_RELEVANCE_SCORE,
    DEFAULT_TOP_K,
    MAX_CONTEXT_MEMORIES,
    ANN_CANDIDATE_K,
    CANDIDATE_MULTIPLIER
)

# Patterns for generic non-personal questions
GENERIC_QUERY_PATTERNS = [
    r"^what is [a-z0-9_\- ]+\?*$",
    r"^how does [a-z0-9_\- ]+ work\?*$",
    r"^explain [a-z0-9_\- ]+\?*$",
    r"^define [a-z0-9_\- ]+\?*$"
]

# Personal indicators
PERSONAL_PRONOUNS = [
    r"\bi\b", r"\bmy\b", r"\bme\b", r"\bmine\b", r"\bour\b", r"\bwe\b"
]

# Historical indicators
HISTORICAL_PATTERNS = [
    r"\b(before|previously|past|used to|did i use|earlier|former|history)\b",
    r"\b(last week|yesterday|ago)\b"
]

# Preference indicators
PREFERENCE_PATTERNS = [
    r"\b(prefer|preference|favorite|favourite|like|love|habit|stance)\b"
]

# Current state indicators
CURRENT_PATTERNS = [
    r"\b(currently|right now|at the moment|today|current|now)\b"
]

class RetrievalEngine:
    def __init__(
        self,
        store: SQLiteMemoryStore,
        embedder: Any,
        ranker: Optional[MemoryRanker] = None,
        min_relevance_threshold: float = MIN_RELEVANCE_SCORE,
        max_context_memories: int = MAX_CONTEXT_MEMORIES,
        ann_candidate_k: int = ANN_CANDIDATE_K,
        candidate_multiplier: int = CANDIDATE_MULTIPLIER,
        enable_state_filtering: bool = True,
        enable_conflict_suppression: bool = True,
        enable_selective_retrieval: bool = True
    ):
        self.store = store
        self.embedder = embedder
        self.ranker = ranker or MemoryRanker()
        self.min_relevance_threshold = min_relevance_threshold
        self.max_context_memories = max_context_memories
        self.ann_candidate_k = ann_candidate_k
        self.candidate_multiplier = candidate_multiplier
        self.enable_state_filtering = enable_state_filtering
        self.enable_conflict_suppression = enable_conflict_suppression
        self.enable_selective_retrieval = enable_selective_retrieval

        self.generic_regexes = [re.compile(p, re.IGNORECASE) for p in GENERIC_QUERY_PATTERNS]
        self.personal_regex = re.compile("|".join(PERSONAL_PRONOUNS), re.IGNORECASE)
        self.hist_regex = re.compile("|".join(HISTORICAL_PATTERNS), re.IGNORECASE)
        self.pref_regex = re.compile("|".join(PREFERENCE_PATTERNS), re.IGNORECASE)
        self.curr_regex = re.compile("|".join(CURRENT_PATTERNS), re.IGNORECASE)

    def analyze_query(self, query: str) -> QueryType:
        """
        Classifies incoming query into QueryType.
        """
        clean_q = query.strip()

        # Check if generic question without personal pronouns
        has_personal = bool(self.personal_regex.search(clean_q))
        if not has_personal:
            for r in self.generic_regexes:
                if r.search(clean_q):
                    return QueryType.NO_MEMORY_REQUIRED

        # Historical query check
        if self.hist_regex.search(clean_q):
            return QueryType.HISTORICAL

        # Preference query check
        if self.pref_regex.search(clean_q):
            return QueryType.PREFERENCE

        # Current query check
        if self.curr_regex.search(clean_q):
            return QueryType.CURRENT

        return QueryType.FACT

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        reference_time: Optional[str] = None
    ) -> RetrievalResult:
        """
        Executes selective retrieval pipeline with full provenance and filtering.
        """
        t_start = time.perf_counter()

        # Step 1: Query Analysis
        query_type = self.analyze_query(query)

        # Early exit if no memory required
        if self.enable_selective_retrieval and query_type == QueryType.NO_MEMORY_REQUIRED:
            t_end = time.perf_counter()
            return RetrievalResult(
                query=query,
                query_type=query_type,
                memories=[],
                provenance=[],
                is_no_memory_required=True,
                latency_ms=(t_end - t_start) * 1000.0
            )

        # Step 2: Candidate Vector Search & Lexical Matching with Oversampling
        candidate_k = max(self.ann_candidate_k, top_k * self.candidate_multiplier)
        query_vec = self.embedder.embed_text(query)
        candidates_raw = self.store.search_candidates(query_vec, top_k=candidate_k)

        expanded_candidates: Dict[str, Tuple[MemoryRecordV1, float]] = {}
        for mem, sim in candidates_raw:
            expanded_candidates[mem.id] = (mem, sim)

        # Lexical entity matching via indexed fact_key and candidate boosting
        query_words = set(re.findall(r"\w+", query.lower()))
        stop_words = {
            "what", "when", "where", "which", "with", "that", "this", "from", "have", "been", "does",
            "currently", "right", "about", "your", "mine", "use", "used", "using", "work", "works",
            "live", "lives", "stay", "stays", "has", "had", "will", "would", "could", "should", "they",
            "them", "their", "the", "and", "for"
        }
        meaningful_query_words = {w for w in query_words if len(w) > 2 and w not in stop_words}
        if "operating system" in query.lower():
            meaningful_query_words.update(["os", "user_os"])
        if meaningful_query_words:
            # Check fact_key index for direct entity correlations
            for word in meaningful_query_words:
                indexed_matches = self.store.find_by_fact_key(word, status_filter=["ACTIVE", "SUPERSEDED", "CONFLICTED"])
                # Also check prefix match for composite keys using indexed B-tree range scan (no table scan)
                with self.store._get_connection() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT * FROM memories WHERE fact_key >= ? AND fact_key < ? AND status IN ('ACTIVE', 'SUPERSEDED', 'CONFLICTED')",
                        (f"{word}_", f"{word}_\uffff")
                    )
                    prefix_matches = [self.store._row_to_memory(r) for r in cur.fetchall()]
                for m in indexed_matches + prefix_matches:
                    if m.id not in expanded_candidates:
                        expanded_candidates[m.id] = (m, 0.85)
                    else:
                        expanded_candidates[m.id] = (m, max(expanded_candidates[m.id][1], 0.85))

            # Also boost candidates already in expanded_candidates based on keyword overlap
            for m_id, (m, sim) in list(expanded_candidates.items()):
                m_words = set(re.findall(r"\w+", m.content.lower()))
                if m.fact_key:
                    m_words.update(re.findall(r"\w+", m.fact_key.lower().replace("_", " ")))
                overlap = meaningful_query_words.intersection(m_words)
                if overlap:
                    overlap_ratio = len(overlap) / len(meaningful_query_words)
                    sim_boost = 0.45 + (0.5 * overlap_ratio)
                    expanded_candidates[m_id] = (m, max(sim, sim_boost))

        for mem, sim in list(expanded_candidates.values())[:15]:
            # Traversal 1: Multi-hop related memories
            for rel_id in mem.related_memory_ids:
                if rel_id not in expanded_candidates:
                    rel_mem = self.store.get_memory(rel_id)
                    if rel_mem:
                        rel_vec = np.frombuffer(rel_mem.embedding, dtype=np.float32) if rel_mem.embedding else None
                        if rel_vec is not None:
                            q_norm = np.linalg.norm(query_vec) or 1.0
                            r_norm = np.linalg.norm(rel_vec) or 1.0
                            r_sim = float(np.dot(query_vec, rel_vec) / (q_norm * r_norm))
                        else:
                            r_sim = sim * 0.9
                        expanded_candidates[rel_id] = (rel_mem, r_sim)

            # Traversal 2: Supersession successor promotion (For CURRENT queries)
            if query_type != QueryType.HISTORICAL and mem.superseded_by:
                curr_succ_id = mem.superseded_by
                while curr_succ_id:
                    succ = self.store.get_memory(curr_succ_id)
                    if not succ:
                        break
                    prev_succ_sim = expanded_candidates.get(succ.id, (succ, 0.0))[1]
                    expanded_candidates[succ.id] = (succ, max(sim, prev_succ_sim))
                    curr_succ_id = succ.superseded_by

        # Step 4: Scoring & Filtering
        scored_candidates = []
        for mem_id, (mem, sim) in expanded_candidates.items():
            final_score, breakdown = self.ranker.score(
                memory=mem,
                cosine_similarity=sim,
                query_type=query_type,
                reference_time=reference_time
            )

            # Strict status filtering for CURRENT queries
            status_str = mem.status.value if hasattr(mem.status, "value") else str(mem.status)
            if self.enable_state_filtering and query_type != QueryType.HISTORICAL:
                if status_str in ("ARCHIVED", "SUPERSEDED", "EXPIRED"):
                    final_score = 0.0

            cutoff = self.min_relevance_threshold if self.enable_selective_retrieval else -1.0
            if final_score >= cutoff:
                scored_candidates.append((mem, sim, final_score, breakdown))

        # Sort by final score descending
        scored_candidates.sort(key=lambda x: x[2], reverse=True)

        # Step 5: Contradiction Suppression & Deduplication
        selected_memories: List[MemoryRecordV1] = []
        selected_ids = set()
        provenance_list: List[RetrievalProvenance] = []
        rank = 1

        for mem, sim, score, breakdown in scored_candidates:
            # Check for conflict with already selected memories
            if self.enable_conflict_suppression:
                has_conflict_with_selected = any(
                    (sel_id in mem.conflicts_with) or (mem.id in self.store.get_memory(sel_id).conflicts_with)
                    for sel_id in selected_ids
                    if self.store.get_memory(sel_id)
                )
                if has_conflict_with_selected:
                    # Suppress the lower-ranked conflicting statement
                    continue

            # Deduplication: suppress near-identical content
            is_dup = any(mem.content.strip().lower() == s.content.strip().lower() for s in selected_memories)
            if is_dup:
                continue

            # Filter out candidates that fall far below the top candidate score
            if selected_memories and score < scored_candidates[0][2] * 0.40:
                continue

            selected_memories.append(mem)
            selected_ids.add(mem.id)

            status_str = mem.status.value if hasattr(mem.status, "value") else str(mem.status)
            prov = RetrievalProvenance(
                query=query,
                memory_id=mem.id,
                similarity_score=round(sim, 4),
                final_score=round(score, 4),
                retrieval_rank=rank,
                reason=f"Selected (Score: {score:.3f}, Status: {status_str})",
                breakdown=breakdown
            )
            provenance_list.append(prov)
            self.store.record_provenance(prov)
            rank += 1

            if len(selected_memories) >= self.max_context_memories:
                break

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        return RetrievalResult(
            query=query,
            query_type=query_type,
            memories=selected_memories,
            provenance=provenance_list,
            is_no_memory_required=False,
            latency_ms=latency_ms
        )
