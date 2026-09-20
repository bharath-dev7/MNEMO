# Official Benchmark Scorecard: Local Memory Engine V1 (LOCMEM V1)
**Generated:** 2026-09-19 11:38:26Z | **Config:** Top-K=5, Total Memories=600

## 1. Executive Summary
| Metric | Value | Engine Assessment |
| :--- | :---: | :--- |
| **Overall Recall@K** | `93.8%` | Coverage of ground-truth relevant memories |
| **Overall Precision@K** | `25.3%` | High precision via selective minimal context |
| **Irrelevant Memory Rate** | `0.0%` | Suppression of noise chatter records |
| **Outdated Memory Rate** | `0.0%` | Zero leakage of superseded/expired memories |
| **Contradiction Injection Rate** | `0.0%` | Suppression of contradictory statements |
| **Answer Correctness** | `87.9%` | Factual alignment and precision |
| **Avg Retrieval Latency** | `139.00 ms` | Multi-factor selective ranking latency |
| **Avg Context Tokens** | `103` | Compact prompt tokens consumed per turn |
| **Avg Retrieved Tokens** | `57` | Recalled memory context tokens |
| **Memory Storage Size** | `1160.0 KB` | Local SQLite footprint |

---

## 2. Scenario Breakdown Table
| Scenario | Probes | Recall@K | Outdated Rate | Noise Rate | Conflict Rate | Answer Acc | Avg Context Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Stable Facts** | 25 | 88.0% | 0.0% | 0.0% | 0.0% | 88.0% | 101 |
| **S2: Temporal Facts** | 20 | 100.0% | 0.0% | 0.0% | 0.0% | 97.5% | 112 |
| **S3: Changed/Mutated Facts** | 25 | 96.0% | 0.0% | 0.0% | 0.0% | 80.0% | 97 |
| **S4: Contradictions** | 20 | 90.0% | 0.0% | 0.0% | 0.0% | 90.0% | 104 |
| **S5: Multi-Hop Facts** | 15 | 90.0% | 0.0% | 0.0% | 0.0% | 80.0% | 109 |
| **S6: Noise Resistance** | 15 | 100.0% | 0.0% | 0.0% | 0.0% | 93.3% | 98 |

---

## 3. Storage & Lifecycle Status Distribution
```json
{
  "ACTIVE": 280,
  "ARCHIVED": 180,
  "EXPIRED": 60,
  "SUPERSEDED": 80
}
```

> [!NOTE]
> This scorecard represents the verified **AFTER** benchmark results for LOCMEM V1.