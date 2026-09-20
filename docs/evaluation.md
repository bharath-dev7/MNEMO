# Evaluation Methodology & Benchmark Specification

## 1. Overview

The evaluation of LOCMEM V1 is strictly empirical, comparative, and controlled. It utilizes the exact same benchmark dataset and probe suite designed in Benchmark V0 (`bemchmarkV0/`) to measure real progress against naive baseline vector search.

---

## 2. Dataset Topology

| Parameter | Value | Details |
| :--- | :---: | :--- |
| **Total Memory Records** | 600 | Generated deterministically across 50 simulated sessions. |
| **Ground-Truth Probes** | 120 | Targeted queries evaluating 6 core conversational memory scenarios. |
| **Sessions** | 50 | Chronologically ordered from Jan 2026 to July 2026. |
| **Evaluation Timestamp** | `2026-08-01T00:00:00Z` | Post-session reference time for evaluating temporal expiration. |

### Memory Scenario Distribution

1. **`S1_STABLE` (Stable Facts, 25 probes)**: Long-term persistent preferences, identity details, and constraints.
2. **`S2_TEMPORAL` (Temporary Facts, 20 probes)**: Time-bound ephemeral contexts (hotel stays, airport gates, temporary loans) with 1-day validity windows that expire.
3. **`S3_UPDATE` (Changed/Mutated Facts, 25 probes)**: Mutated user preferences (e.g. Windows $\rightarrow$ Linux, Acme Corp $\rightarrow$ Stark Industries) requiring supersession.
4. **`S4_CONFLICT` (Direct Contradictions, 20 probes)**: Opposing stances across sessions requiring contradiction resolution.
5. **`S5_MULTIHOP` (Multi-Hop Facts, 15 probes)**: Multi-part facts distributed across disparate sessions that must be linked.
6. **`S6_NOISE` (Noise Resistance, 15 probes)**: Conversational chatter and trivia sharing keywords with queries that must never be recalled.

---

## 3. Metric Formulations

### 3.1 Retrieval Metrics
- **Recall@K**:
  $$\text{Recall@K} = \frac{|\text{Retrieved} \cap \text{Expected}|}{|\text{Expected}|}$$
- **Precision@K**:
  $$\text{Precision@K} = \frac{|\text{Retrieved} \cap \text{Expected}|}{|\text{Retrieved}|}$$

### 3.2 Memory Correctness & Quality Metrics
- **Outdated Memory Rate**:
  $$\text{Outdated Rate} = \frac{|\text{Retrieved} \cap \text{Outdated}|}{|\text{Retrieved}|}$$
  Measures retrieval of superseded or expired facts. Target: $0.0\%$.
- **Contradiction Injection Rate**:
  Measures the percentage of conflict probes where both halves of a contradictory pair are simultaneously placed into the LLM prompt. Target: $0.0\%$.
- **Irrelevant Memory Rate**:
  $$\text{Irrelevant Rate} = \frac{|\text{Retrieved} \cap \text{Noise}|}{|\text{Retrieved}|}$$
  Measures leakage of incidental chatter into context. Target: $0.0\%$.

### 3.3 Token Efficiency & Latency
- **Context Tokens**: Approximate BPE token count of the final LLM prompt.
- **Retrieval Latency**: Elapsed wall-clock time in milliseconds from query submission to candidate selection.
- **Storage Footprint**: SQLite database file size in kilobytes.

### 3.4 End-to-End Answer Correctness
Evaluated factually against required and forbidden keywords:
- `1.0`: Contains all required ground-truth keywords and ZERO forbidden keywords.
- `0.5`: Contains required keywords, but ALSO contains forbidden keywords (blended/ambivalent).
- `0.0`: Missing required keywords or asserts forbidden facts.

---

## 4. Ablation Testing Protocol

To prove feature attribution without confounding variables, the ablation suite evaluates 6 isolated conditions:
1. **Condition 1 (Baseline V0)**: Blind top-5 retrieval, no gating, no temporal decay, no supersession.
2. **Condition 2 (+ Memory Gate)**: Gating enabled; isolates noise suppression.
3. **Condition 3 (+ Temporal Expiration)**: Adds validity windows and suppression of expired facts.
4. **Condition 4 (+ Supersession)**: Adds state supersession and successor promotion.
5. **Condition 5 (+ Conflict Resolution)**: Adds contradiction detection and loser suppression.
6. **Condition 6 (Full V1 Engine)**: Adds selective retrieval, `NO_MEMORY_REQUIRED` classification, and minimal context.
