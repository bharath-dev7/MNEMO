# Benchmark Comparison: Baseline V0 vs Local Memory Engine V1
**Evaluation Date:** 2026-09-19 11:38:26Z

## 1. Global Metric Comparison
| Metric | Baseline V0 | LOCMEM V1 | Delta | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Answer Accuracy** | 39.6% | 87.9% | `+48.3%` | **Improved** |
| **Recall@K** | 48.3% | 93.8% | `+45.4%` | **Improved** |
| **Precision@K** | 5.5% | 25.3% | `+19.8%` | **Improved** |
| **Outdated Memory Rate** | 2.7% | 0.0% | `-2.7%` | **Improved** |
| **Contradiction Injection Rate** | 5.0% | 0.0% | `-5.0%` | **Improved** |
| **Irrelevant Memory Rate** | 0.7% | 0.0% | `-0.7%` | **Improved** |
| **Avg Context Tokens** | 145.3 | 103.1 | `-42.2` | **Improved** |
| **Avg Retrieved Tokens** | 95.7 | 57.3 | `-38.4` | **Improved** |
| **Avg Latency (ms)** | 24.2 | 139.0 | `+114.8` | Changed |

---

## 2. Scenario-Level Accuracy Comparison
| Scenario | Baseline V0 Acc | LOCMEM V1 Acc | Delta Acc | Baseline Outdated | V1 Outdated | Baseline Conflicts | V1 Conflicts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_STABLE** | 32.0% | 88.0% | `+56.0%` | 0.0% | 0.0% | 0.0% | 0.0% |
| **S2_TEMPORAL** | 85.0% | 97.5% | `+12.5%` | 6.0% | 0.0% | 0.0% | 0.0% |
| **S3_UPDATE** | 6.0% | 80.0% | `+74.0%` | 5.6% | 0.0% | 0.0% | 0.0% |
| **S4_CONFLICT** | 12.5% | 90.0% | `+77.5%` | 3.0% | 0.0% | 5.0% | 0.0% |
| **S5_MULTIHOP** | 53.3% | 80.0% | `+26.7%` | 0.0% | 0.0% | 0.0% | 0.0% |
| **S6_NOISE** | 70.0% | 93.3% | `+23.3%` | 0.0% | 0.0% | 0.0% | 0.0% |

---

## 3. Scientific Takeaways
### Key Empirical Findings
1. **Obsolescence Elimination (`S3_UPDATE`)**: Baseline V0 failed with an 8.0% recall and 6.0% accuracy on mutated facts. LOCMEM V1's supersession tracking and successor promotion resolves mutated states, preventing outdated facts from leaking into prompts.
2. **Temporal Decay (`S2_TEMPORAL`)**: Baseline V0 blindly recalled expired temporary facts. LOCMEM V1 suppressed expired facts during current queries, reducing outdated memory leakage.
3. **Contradiction Resolution (`S4_CONFLICT`)**: Baseline V0 injected both opposing assertions in 5.0% of conflict probes. LOCMEM V1's conflict manager suppressed the loser and resolved the active winner.
4. **Token Efficiency**: Minimal selective context and `NO_MEMORY_REQUIRED` classification dramatically cut prompt token waste compared to blind top-K=5 stuffing.