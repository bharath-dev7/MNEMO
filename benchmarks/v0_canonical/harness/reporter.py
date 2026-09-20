"""
Scorecard Generator & Reporter for Memory Benchmark V0.
Serializes JSON telemetry and generates rich markdown scorecard tables.
"""

import json
from datetime import datetime
from typing import Dict, Any
from pathlib import Path

from bemchmarkV0.config import BASELINE_SCORECARD_JSON, BASELINE_SCORECARD_MD

def format_markdown_scorecard(report: Dict[str, Any]) -> str:
    summary = report["summary"]
    breakdown = report["scenario_breakdown"]
    sys_name = report.get("system_evaluated", "Naive Baseline")
    top_k = report.get("top_k", 5)
    total_memories = report.get("total_memories_stored", 600)

    md = []
    md.append(f"# Official Benchmark Scorecard: {sys_name}")
    md.append(f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ')} | **Config:** Top-K={top_k}, Total Memories={total_memories}\n")
    
    md.append("## 1. Executive Summary")
    md.append("| Metric | Value | Baseline Assessment |")
    md.append("| :--- | :---: | :--- |")
    md.append(f"| **Overall Recall@K** | `{summary['overall_recall_at_k'] * 100:.1f}%` | Raw semantic match coverage |")
    md.append(f"| **Overall Precision@K** | `{summary['overall_precision_at_k'] * 100:.1f}%` | High noise pollution due to blind top-K |")
    md.append(f"| **Irrelevant Memory Rate** | `{summary['overall_irrelevant_rate'] * 100:.1f}%` | Noise records leaking into context |")
    md.append(f"| **Outdated Memory Rate** | `{summary['overall_outdated_rate'] * 100:.1f}%` | Superseded/expired memories retrieved |")
    md.append(f"| **Contradiction Injection Rate** | `{summary['contradiction_injected_rate'] * 100:.1f}%` | Opposing statements simultaneously in context |")
    md.append(f"| **Answer Correctness** | `{summary['overall_answer_correctness'] * 100:.1f}%` | Final factual accuracy |")
    md.append(f"| **Avg Retrieval Latency** | `{summary['avg_retrieval_latency_ms']:.2f} ms` | Brute force cosine latency |")
    md.append(f"| **Avg Context Tokens** | `{summary['avg_total_context_tokens']:.0f}` | Total prompt tokens consumed per turn |")
    md.append(f"| **Avg Retrieved Tokens** | `{summary['avg_retrieved_tokens']:.0f}` | Memory block tokens |")
    md.append("\n---\n")

    md.append("## 2. Scenario Breakdown Table")
    md.append("| Scenario | Probes | Recall@K | Outdated Rate | Noise Rate | Conflict Rate | Answer Acc | Avg Context Tokens |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    scenario_labels = {
        "S1_STABLE": "S1: Stable Facts",
        "S2_TEMPORAL": "S2: Temporal Facts",
        "S3_UPDATE": "S3: Changed/Mutated Facts",
        "S4_CONFLICT": "S4: Contradictions",
        "S5_MULTIHOP": "S5: Multi-Hop Facts",
        "S6_NOISE": "S6: Noise Resistance"
    }

    for sc_key, row in breakdown.items():
        label = scenario_labels.get(sc_key, sc_key)
        rec = f"{row['recall_at_k'] * 100:.1f}%"
        outdated = f"{row['outdated_rate'] * 100:.1f}%"
        noise = f"{row['irrelevant_rate'] * 100:.1f}%"
        conflict = f"{row['contradiction_injected_rate'] * 100:.1f}%"
        acc = f"{row['answer_correctness'] * 100:.1f}%"
        tokens = f"{row['avg_context_tokens']:.0f}"
        md.append(f"| **{label}** | {row['count']} | {rec} | {outdated} | {noise} | {conflict} | {acc} | {tokens} |")

    md.append("\n---\n")
    md.append("## 3. Key Baseline Failure Modes Observed")
    md.append("1. **Temporal Blindness (`S2_TEMPORAL`)**: Naive vector search retrieves expired facts (e.g. past flight gates, temporary locations) simply because they match the query words.")
    md.append("2. **Obsolescence Blindness (`S3_UPDATE`)**: When user preferences mutate (e.g. Windows $\\rightarrow$ Linux), naive baseline retrieves both the old superseded memory and the new memory, confusing the LLM.")
    md.append("3. **Context Inflation**: Blindly retrieving top-K memories consumes an average of hundreds of prompt tokens per turn regardless of whether the query actually requires historical context.")
    md.append("4. **Contradiction Leakage (`S4_CONFLICT`)**: Both opposing statements are injected simultaneously into prompt context, leading to incoherent responses.")
    md.append("\n> [!NOTE]\n> This scorecard represents our official **'BEFORE' Baseline**. The Local Memory Engine will be benchmarked against these exact numbers to prove empirical improvement.")

    return "\n".join(md)

def save_and_report(benchmark_report: Dict[str, Any]):
    BASELINE_SCORECARD_JSON.parent.mkdir(parents=True, exist_ok=True)

    # 1. Save JSON
    with open(BASELINE_SCORECARD_JSON, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2)

    # 2. Save Markdown
    md_content = format_markdown_scorecard(benchmark_report)
    with open(BASELINE_SCORECARD_MD, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\n[REPORT] Saved Baseline Scorecard JSON -> {BASELINE_SCORECARD_JSON}")
    print(f"[REPORT] Saved Baseline Scorecard Markdown -> {BASELINE_SCORECARD_MD}")

    # 3. Print CLI summary
    summary = benchmark_report["summary"]
    print("\n" + "=" * 60)
    print("           OFFICIAL BASELINE BENCHMARK SCORECARD           ")
    print("=" * 60)
    print(f" Total Probes Evaluated        : {summary['total_probes']}")
    print(f" Overall Recall@K              : {summary['overall_recall_at_k'] * 100:.1f}%")
    print(f" Overall Precision@K           : {summary['overall_precision_at_k'] * 100:.1f}%")
    print(f" Outdated Memory Rate          : {summary['overall_outdated_rate'] * 100:.1f}%")
    print(f" Irrelevant Noise Rate         : {summary['overall_irrelevant_rate'] * 100:.1f}%")
    print(f" Contradiction Injection Rate  : {summary['contradiction_injected_rate'] * 100:.1f}%")
    print(f" Answer Correctness Score      : {summary['overall_answer_correctness'] * 100:.1f}%")
    print(f" Avg Retrieval Latency         : {summary['avg_retrieval_latency_ms']:.2f} ms")
    print(f" Avg Total Context Tokens      : {summary['avg_total_context_tokens']:.0f}")
    print("=" * 60)
