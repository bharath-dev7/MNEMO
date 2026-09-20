"""
Automated Benchmark Runner for LOCMEM V1.
Executes the exact 120 ground-truth probes against LOCMEM V1 across the 6 scenarios.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List
from tqdm import tqdm

from engine.config import (
    MEMORIES_FILE,
    GROUND_TRUTH_PROBES_FILE,
    PROJECT_ROOT,
    DEFAULT_TOP_K
)
from engine.manager import MemoryManager
from engine.agent import IntelligentMemoryAgent
from bemchmarkV0.data.schema import MemoryRecord, GroundTruthProbe
from bemchmarkV0.baseline.embedder import get_default_embedder
from bemchmarkV0.eval_spec.metrics import (
    compute_recall_at_k,
    compute_precision_at_k,
    compute_irrelevant_rate,
    compute_outdated_rate,
    compute_contradiction_injected,
    evaluate_answer_correctness,
    aggregate_probe_metrics
)

# Reference evaluation timestamp representing "now" at the conclusion of all 50 sessions
BENCHMARK_EVAL_TIME = "2026-08-01T00:00:00Z"
V1_BENCHMARK_DB = PROJECT_ROOT / "benchmarkV1" / "v1_benchmark.db"

def run_v1_benchmark(
    top_k: int = DEFAULT_TOP_K,
    show_progress: bool = True,
    db_path: Path = V1_BENCHMARK_DB,
    custom_manager: MemoryManager = None
) -> Dict[str, Any]:
    """
    Runs complete benchmark suite against LOCMEM V1.
    """
    # 1. Load Data
    with open(MEMORIES_FILE, "r", encoding="utf-8") as f:
        raw_memories = json.load(f)
    memories = [MemoryRecord(**m) for m in raw_memories]

    with open(GROUND_TRUTH_PROBES_FILE, "r", encoding="utf-8") as f:
        raw_probes = json.load(f)
    probes = [GroundTruthProbe(**p) for p in raw_probes]

    # 2. Setup Embedder and Store
    corpus = [m.content for m in memories] + [p.question for p in probes]
    embedder = get_default_embedder(fit_corpus=corpus)

    if custom_manager is not None:
        manager = custom_manager
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        manager = MemoryManager(db_path=db_path, embedder=embedder)
        manager.clear()

        # Ingest all 600 records through V1 Ingestion Pipeline
        for m in (tqdm(memories, desc="Ingesting Memories into V1") if show_progress else memories):
            manager.ingest(
                content=m.content,
                timestamp=m.timestamp,
                record_id=m.id,
                declared_category=m.category.value if hasattr(m.category, "value") else str(m.category),
                fact_key=m.fact_key,
                explicit_supersedes_id=m.supersedes_id,
                explicit_expires_at=m.expires_at,
                explicit_conflicts_with_id=m.conflicts_with_id,
                session_id=m.session_id
            )

    # 3. Setup Intelligent V1 Agent
    agent = IntelligentMemoryAgent(manager=manager)

    # 4. Evaluate Probes
    probe_results: List[Dict[str, Any]] = []
    iterator = tqdm(probes, desc="Benchmarking V1 Probes") if show_progress else probes

    for probe in iterator:
        res = agent.answer_query(probe.question, reference_time=BENCHMARK_EVAL_TIME)
        retrieved_ids = res["retrieved_ids"]

        recall = compute_recall_at_k(retrieved_ids, probe.expected_memory_ids)
        precision = compute_precision_at_k(retrieved_ids, probe.expected_memory_ids)
        irrelevant_rate = compute_irrelevant_rate(retrieved_ids, probe.noise_memory_ids)
        outdated_rate = compute_outdated_rate(retrieved_ids, probe.outdated_memory_ids)

        has_conflicts = len(probe.conflicting_pair_ids) > 0
        contradiction_injected = compute_contradiction_injected(retrieved_ids, probe.conflicting_pair_ids)

        correctness = evaluate_answer_correctness(
            res["generated_answer"],
            probe.required_keywords,
            probe.forbidden_keywords
        )

        probe_results.append({
            "probe_id": probe.probe_id,
            "scenario": probe.scenario.value if hasattr(probe.scenario, "value") else str(probe.scenario),
            "question": probe.question,
            "expected_memory_ids": probe.expected_memory_ids,
            "retrieved_ids": retrieved_ids,
            "outdated_memory_ids": probe.outdated_memory_ids,
            "recall_at_k": recall,
            "precision_at_k": precision,
            "irrelevant_rate": irrelevant_rate,
            "outdated_rate": outdated_rate,
            "has_conflicting_pairs": has_conflicts,
            "contradiction_injected": contradiction_injected,
            "retrieval_latency_ms": res["retrieval_latency_ms"],
            "retrieved_tokens": res["retrieved_tokens"],
            "total_context_tokens": res["total_context_tokens"],
            "generated_answer": res["generated_answer"],
            "ground_truth_answer": probe.ground_truth_answer,
            "answer_correctness": correctness,
            "provenance": res.get("provenance", [])
        })

    # 5. Aggregate Telemetry
    report = aggregate_probe_metrics(probe_results)
    report["system_evaluated"] = "Local Memory Engine V1 (LOCMEM V1)"
    report["top_k"] = top_k
    report["total_memories_stored"] = len(memories)
    report["status_counts"] = manager.get_status_counts()

    # DB Storage size in KB
    if db_path.exists():
        report["db_size_kb"] = round(os.path.getsize(db_path) / 1024, 2)
    else:
        report["db_size_kb"] = 0.0

    return report
