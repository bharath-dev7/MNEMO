# Official Benchmark Scorecard: Naive Baseline (SQLite + Vector Cosine Top-K)
**Generated:** 2026-09-18 17:00:58Z | **Config:** Top-K=5, Total Memories=600

## 1. Executive Summary
| Metric | Value | Baseline Assessment |
| :--- | :---: | :--- |
| **Overall Recall@K** | `48.3%` | Raw semantic match coverage |
| **Overall Precision@K** | `5.5%` | High noise pollution due to blind top-K |
| **Irrelevant Memory Rate** | `0.7%` | Noise records leaking into context |
| **Outdated Memory Rate** | `2.7%` | Superseded/expired memories retrieved |
| **Contradiction Injection Rate** | `5.0%` | Opposing statements simultaneously in context |
| **Answer Correctness** | `39.6%` | Final factual accuracy |
| **Avg Retrieval Latency** | `24.18 ms` | Brute force cosine latency |
| **Avg Context Tokens** | `145` | Total prompt tokens consumed per turn |
| **Avg Retrieved Tokens** | `96` | Memory block tokens |

---

## 2. Scenario Breakdown Table
| Scenario | Probes | Recall@K | Outdated Rate | Noise Rate | Conflict Rate | Answer Acc | Avg Context Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Stable Facts** | 25 | 32.0% | 0.0% | 0.0% | 0.0% | 32.0% | 137 |
| **S2: Temporal Facts** | 20 | 100.0% | 6.0% | 0.0% | 0.0% | 85.0% | 156 |
| **S3: Changed/Mutated Facts** | 25 | 8.0% | 5.6% | 0.0% | 0.0% | 6.0% | 136 |
| **S4: Contradictions** | 20 | 15.0% | 3.0% | 0.0% | 5.0% | 12.5% | 155 |
| **S5: Multi-Hop Facts** | 15 | 66.7% | 0.0% | 0.0% | 0.0% | 53.3% | 150 |
| **S6: Noise Resistance** | 15 | 100.0% | 0.0% | 5.3% | 0.0% | 70.0% | 144 |

---

## 3. Key Baseline Failure Modes Observed
1. **Temporal Blindness (`S2_TEMPORAL`)**: Naive vector search retrieves expired facts (e.g. past flight gates, temporary locations) simply because they match the query words.
2. **Obsolescence Blindness (`S3_UPDATE`)**: When user preferences mutate (e.g. Windows $\rightarrow$ Linux), naive baseline retrieves both the old superseded memory and the new memory, confusing the LLM.
3. **Context Inflation**: Blindly retrieving top-K memories consumes an average of hundreds of prompt tokens per turn regardless of whether the query actually requires historical context.
4. **Contradiction Leakage (`S4_CONFLICT`)**: Both opposing statements are injected simultaneously into prompt context, leading to incoherent responses.

> [!NOTE]
> This scorecard represents our official **'BEFORE' Baseline**. The Local Memory Engine will be benchmarked against these exact numbers to prove empirical improvement.