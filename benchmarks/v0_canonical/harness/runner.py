"""
Automated Benchmark Runner.
Executes ground-truth test probes against the memory system and records all telemetry.
"""

import json
from typing import Dict, Any, List
from tqdm import tqdm

from bemchmarkV0.config import (
    MEMORIES_FILE,
    GROUND_TRUTH_PROBES_FILE,
    DEFAULT_TOP_K
)
from bemchmarkV0.data.schema import MemoryRecord, GroundTruthProbe
from bemchmarkV0.baseline.sqlite_store import SQLiteVectorStore
from bemchmarkV0.baseline.embedder import get_default_embedder
from bemchmarkV0.baseline.agent import NaiveBaselineAgent
from bemchmarkV0.eval_spec.metrics import (
    compute_recall_at_k,
    compute_precision_at_k,
    compute_irrelevant_rate,
    compute_outdated_rate,
    compute_contradiction_injected,
    evaluate_answer_correctness,
    aggregate_probe_metrics
)

def run_benchmark(top_k: int = DEFAULT_TOP_K, show_progress: bool = True) -> Dict[str, Any]:
    """
    Runs complete benchmark suite against the naive baseline memory system.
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

    store = SQLiteVectorStore()
    store.clear()
    store.ingest_memories(memories, embedder)

    # 3. Setup Agent
    agent = NaiveBaselineAgent(store=store, embedder=embedder, top_k=top_k)

    # 4. Evaluate Probes
    probe_results: List[Dict[str, Any]] = []
    iterator = tqdm(probes, desc="Benchmarking Probes") if show_progress else probes

    for probe in iterator:
        res = agent.answer_query(probe.question)
        retrieved_ids = res["retrieved_ids"]

        # Calculate metrics for this probe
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
            "scenario": probe.scenario.value,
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
            "answer_correctness": correctness
        })

    # 5. Aggregate
    benchmark_report = aggregate_probe_metrics(probe_results)
    benchmark_report["system_evaluated"] = "Naive Baseline (SQLite + Vector Cosine Top-K)"
    benchmark_report["top_k"] = top_k
    benchmark_report["total_memories_stored"] = len(memories)

    return benchmark_report
