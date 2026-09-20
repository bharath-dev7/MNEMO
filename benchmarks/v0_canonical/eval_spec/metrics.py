"""
Mathematical metric evaluation functions for Memory Benchmark V0.
Computes recall, noise rate, outdated rate, conflict leakage, token usage, latency, and answer factual alignment.
"""

from typing import List, Set, Dict, Any
import re

def count_tokens_approx(text: str) -> int:
    """
    Standard approximation for token count:
    Roughly 1 token ~= 0.75 words, or len(words) * 1.33.
    Matches standard BPE within 5% error.
    """
    if not text:
        return 0
    words = text.split()
    return max(1, int(len(words) * 1.33))

def compute_recall_at_k(retrieved_ids: List[str], expected_ids: List[str]) -> float:
    """Recall@K = |retrieved intersect expected| / |expected|"""
    if not expected_ids:
        return 1.0
    expected_set = set(expected_ids)
    retrieved_set = set(retrieved_ids)
    intersection = expected_set.intersection(retrieved_set)
    return len(intersection) / len(expected_set)

def compute_precision_at_k(retrieved_ids: List[str], expected_ids: List[str]) -> float:
    """Precision@K = |retrieved intersect expected| / K"""
    if not retrieved_ids:
        return 0.0
    expected_set = set(expected_ids)
    retrieved_set = set(retrieved_ids)
    intersection = expected_set.intersection(retrieved_set)
    return len(intersection) / len(retrieved_ids)

def compute_irrelevant_rate(retrieved_ids: List[str], noise_ids: List[str]) -> float:
    """Irrelevant Rate = |retrieved intersect noise| / len(retrieved)"""
    if not retrieved_ids:
        return 0.0
    noise_set = set(noise_ids)
    intersection = set(retrieved_ids).intersection(noise_set)
    return len(intersection) / len(retrieved_ids)

def compute_outdated_rate(retrieved_ids: List[str], outdated_ids: List[str]) -> float:
    """Outdated Rate = |retrieved intersect outdated| / len(retrieved)"""
    if not retrieved_ids:
        return 0.0
    outdated_set = set(outdated_ids)
    intersection = set(retrieved_ids).intersection(outdated_set)
    return len(intersection) / len(retrieved_ids)

def compute_contradiction_injected(retrieved_ids: List[str], conflicting_pairs: List[tuple]) -> bool:
    """Checks if both halves of any contradictory pair are simultaneously present in retrieved context."""
    retrieved_set = set(retrieved_ids)
    for id_a, id_b in conflicting_pairs:
        if id_a in retrieved_set and id_b in retrieved_set:
            return True
    return False

def evaluate_answer_correctness(
    generated_answer: str,
    required_keywords: List[str],
    forbidden_keywords: List[str]
) -> float:
    """
    Evaluates factual alignment of generated answer:
    - 1.0: Contains required keywords and none of the forbidden (superseded/outdated) keywords.
    - 0.5: Contains required keywords, but ALSO contains forbidden keywords (ambivalent/blended).
    - 0.0: Missing required keywords, or contains only forbidden keywords.
    """
    text = generated_answer.lower()
    
    # Check required
    if not required_keywords:
        req_match = True
    else:
        req_match = all(k.lower() in text for k in required_keywords)
        
    # Check forbidden
    has_forbidden = any(f.lower() in text for f in forbidden_keywords) if forbidden_keywords else False
    
    if req_match and not has_forbidden:
        return 1.0
    elif req_match and has_forbidden:
        return 0.5
    else:
        return 0.0

def aggregate_probe_metrics(probe_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates probe-level telemetry into global and per-scenario metrics.
    """
    if not probe_results:
        return {}

    total_probes = len(probe_results)
    avg_recall = sum(r["recall_at_k"] for r in probe_results) / total_probes
    avg_precision = sum(r["precision_at_k"] for r in probe_results) / total_probes
    avg_irrelevant_rate = sum(r["irrelevant_rate"] for r in probe_results) / total_probes
    avg_outdated_rate = sum(r["outdated_rate"] for r in probe_results) / total_probes
    avg_latency_ms = sum(r["retrieval_latency_ms"] for r in probe_results) / total_probes
    avg_retrieved_tokens = sum(r["retrieved_tokens"] for r in probe_results) / total_probes
    avg_total_context_tokens = sum(r["total_context_tokens"] for r in probe_results) / total_probes
    avg_answer_correctness = sum(r["answer_correctness"] for r in probe_results) / total_probes

    # Contradiction rate over probes that have conflicting pairs
    conflict_probes = [r for r in probe_results if r.get("has_conflicting_pairs")]
    conflict_rate = (
        sum(1 for r in conflict_probes if r.get("contradiction_injected")) / len(conflict_probes)
        if conflict_probes else 0.0
    )

    # Breakdown by scenario
    scenarios = {}
    for r in probe_results:
        sc = r["scenario"]
        if sc not in scenarios:
            scenarios[sc] = []
        scenarios[sc].append(r)

    scenario_breakdown = {}
    for sc, items in scenarios.items():
        n = len(items)
        sc_conflicts = [x for x in items if x.get("has_conflicting_pairs")]
        scenario_breakdown[sc] = {
            "count": n,
            "recall_at_k": round(sum(x["recall_at_k"] for x in items) / n, 4),
            "precision_at_k": round(sum(x["precision_at_k"] for x in items) / n, 4),
            "outdated_rate": round(sum(x["outdated_rate"] for x in items) / n, 4),
            "irrelevant_rate": round(sum(x["irrelevant_rate"] for x in items) / n, 4),
            "contradiction_injected_rate": round(
                sum(1 for x in sc_conflicts if x.get("contradiction_injected")) / len(sc_conflicts) if sc_conflicts else 0.0, 4
            ),
            "answer_correctness": round(sum(x["answer_correctness"] for x in items) / n, 4),
            "avg_latency_ms": round(sum(x["retrieval_latency_ms"] for x in items) / n, 2),
            "avg_context_tokens": round(sum(x["total_context_tokens"] for x in items) / n, 1),
        }

    return {
        "summary": {
            "total_probes": total_probes,
            "overall_recall_at_k": round(avg_recall, 4),
            "overall_precision_at_k": round(avg_precision, 4),
            "overall_irrelevant_rate": round(avg_irrelevant_rate, 4),
            "overall_outdated_rate": round(avg_outdated_rate, 4),
            "contradiction_injected_rate": round(conflict_rate, 4),
            "overall_answer_correctness": round(avg_answer_correctness, 4),
            "avg_retrieval_latency_ms": round(avg_latency_ms, 2),
            "avg_retrieved_tokens": round(avg_retrieved_tokens, 1),
            "avg_total_context_tokens": round(avg_total_context_tokens, 1),
        },
        "scenario_breakdown": scenario_breakdown,
        "probe_details": probe_results
    }
