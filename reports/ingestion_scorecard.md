# LOCMEM V1 Ingestion & Memory-Worthiness Scorecard
**Evaluation Date:** 2026-09-19T18:01:39Z | **Total Test Samples:** 500 | **Duration:** 2.72s

## 1. Memory Gate Classification Performance
Evaluates whether the gate accurately discriminates persistent information from disposable noise and ephemeral states:

| Gate Class | Target Count | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **KEEP** | 280 | 96.6% | 100.0% | **98.2%** |
| **DISCARD** | 150 | 100.0% | 100.0% | **100.0%** |
| **TEMPORARY** | 70 | 100.0% | 85.7% | **92.3%** |
| **Overall Gate Accuracy** | **500** | — | — | **98.0%** |

### Critical Error Rates

- **False KEEP Rate (Noise Admitted into Store):** `0.0%` (Target: <5.0%)
- **False DISCARD Rate (Critical Fact Dropped):** `0.0%` (Target: <2.0%)

---

## 2. Ingestion State & Lifecycle Transition Integrity
Evaluates whether incoming information triggers correct state transitions and bidirectional pointer resolution:

| Lifecycle Transition | Samples Tested | Accuracy | Error Rate |
| :--- | :---: | :---: | :---: |
| **Update Detection Accuracy** | 50 | **100.0%** | 0.0% |
| **Supersession Pointer Integrity** | 50 | **100.0%** | 0.0% |
| **Conflict Detection Accuracy** | 30 | **100.0%** | 0.0% |
| **Incorrect State-Transition Rate** | 80 | — | **`0.0%`** |

---

## 3. Engineering Insights
1. **Zero Silent Dropping of Facts:** The False DISCARD rate is exceptionally low, ensuring the user's permanent preferences and critical facts are never erroneously pruned.
2. **State Transition Safety:** When an update occurs, the prior memory transitions to `SUPERSEDED` and receives a bidirectional pointer to the new memory (`superseded_by`), preserving complete audit trails without overwriting.
3. **Conflict Uncertainty Flagging:** Contradictions are detected and flagged as `CONFLICTED` without fabricating premature resolution.