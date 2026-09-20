# LOCMEM V1 Adversarial Stress Test Results
**Date:** 2026-09-19T17:59:47Z | **Pass Rate:** **7/7 (100.0%)**

## 1. Adversarial Test Summary Matrix

| Adversarial Stress Scenario | Status | Result Detail |
| :--- | :---: | :--- |
| **1. Rapid State Changes & Cyclic Reversion** | `[PASS]` | Retrieved: ['I switched back to Windows.'] | Expected: Windows (latest state A2 active, earlier states superseded) |
| **2. Ambiguous Updates (Non-exclusive Coexistence)** | `[PASS]` | Prior state status: ACTIVE | Did not falsely invalidate Windows based on casual ambiguous remark. |
| **3. Domain-Specific Partial Updates** | `[PASS]` | Gaming: ['I use Windows for PC gaming.'] | Dev: ['I use Linux for software development.'] |
| **4. Conflicting Confidence Disparity** | `[PASS]` | Retrieved: ['I strictly develop backend services in Python.'] | Correctly suppressed 0.35 confidence hearsay in favor of 0.98 explicit fact. |
| **5. Historical vs Current Query Discrimination** | `[PASS]` | Current: ['I currently reside in Tokyo permanently.'] | Historical: ['I lived in Rome during my graduate studies.'] |
| **6. Negation & Discontinuation Assertions** | `[PASS]` | Retrieved: ['I do not use Java anymore.'] | Successfully prioritized active negation over outdated preference. |
| **7. Duplicate Memory Accumulation & Deduplication** | `[PASS]` | Active records stored: 1 (Expected 1 active record, prior duplicates superseded/deduplicated) |

---

## 2. Key Findings & Architectural Resilience
1. **Cyclic Reversions Handled:** Returning to an earlier state (Windows -> Linux -> Windows) does not create circular pointer loops; the newest assertion forms the active head of the supersession graph.
2. **Confidence Weighting Prevents Gossip Pollution:** Weak indirect assertions (confidence < 0.50) are successfully filtered out when high-confidence direct statements exist.
3. **Dual-Domain Coexistence:** Domain-specific statements ('Windows for gaming', 'Linux for development') coexist safely because their topics are distinct.
4. **Temporal Scope Discrimination:** Current queries strictly enforce active status filtering, while historical queries dynamically allow superseded records to be surfaced.
5. **Deduplication Safeguards:** Exact duplicate statements do not produce duplicate active records in context retrieval.