# Retrieval & Ranking in LOCMEM V1

## 1. Overview

LOCMEM V1 replaces blind, static top-$K$ context stuffing with an intelligent, multi-stage selective retrieval engine.

```
       Query ("What operating system do I use right now?")
                              │
                              ▼
                     [ Query Analysis ]
                   (Classify as CURRENT)
                              │
                              ▼
                [ Hybrid Candidate Retrieval ]
               (Vector Cosine + Lexical Overlap)
                              │
                              ▼
              [ Candidate Graph Expansion ]
       (Follow Supersession Pointers & Multi-Hop Links)
                              │
                              ▼
                [ Transparent Multi-Factor Scoring ]
             (State, Temporal, Confidence, Importance)
                              │
                              ▼
               [ Contradiction & Noise Filtering ]
                (Suppress Losers & Sub-Threshold)
                              │
                              ▼
                  [ Compact Minimal Context ]
             (1–3 Authoritative Active Memories)
```

---

## 2. Query Intent Classification

Before querying the vector index, LOCMEM V1 analyzes the user prompt to determine the retrieval modality:

1. **`NO_MEMORY_REQUIRED`**: General conceptual or world-knowledge queries lacking personal pronouns (e.g. *"What is Python?"*). The engine returns immediately with 0 memory tokens, preventing context inflation.
2. **`HISTORICAL`**: Inquiries explicitly referencing past states (e.g. *"What was my OS before Linux?"*). Shifts state weighting to permit `SUPERSEDED` and `EXPIRED` memories.
3. **`CURRENT`**: Real-time queries (e.g. *"Where am I right now?"*, *"What is my current laptop?"*). Strictly suppresses superseded and expired memories.
4. **`PREFERENCE`**: Taste, habit, or opinion inquiries.
5. **`RELATIONSHIP`**: Queries addressing multi-component technical architectures or personal relations.

---

## 3. Multi-Factor Scoring Formula

Rather than treating raw cosine similarity as ground truth, LOCMEM V1 scores each candidate memory using an explainable mathematical formula:

$$\text{FinalScore} = \text{Sim} \times w_{\text{state}} \times w_{\text{temporal}} \times w_{\text{confidence}} \times w_{\text{importance}}$$

### Factor Weights

| Factor | Weight Range | Function |
| :--- | :---: | :--- |
| **Cosine Similarity ($\text{Sim}$)** | $0.0 \dots 1.0$ | Lexical/semantic alignment between prompt and memory vector. |
| **State Weight ($w_{\text{state}}$)** | `1.0` (Active) / `0.05` (Superseded) / `0.0` (Archived) | Enforces factual recency and authority for current queries. |
| **Temporal Weight ($w_{\text{temporal}}$)** | `1.0` (Valid) / `0.01` (Expired) | Drops expired facts out of active context. |
| **Epistemic Confidence ($w_{\text{conf}}$)** | $0.0 \dots 1.0$ | Reflects certainty of memory extraction. |
| **Importance Weight ($w_{\text{importance}}$)** | $0.5 \dots 1.0$ | Scale factor emphasizing core user facts over filler. |

---

## 4. Graph Traversal Mechanisms

### Supersession Traversal
When a query matches terms of an older fact (e.g., query asks for "operating system", matching older memory *"My primary operating system is Windows 11"*), the engine identifies that this memory has a `superseded_by` pointer. It automatically traverses to the active successor (*"Switched entirely to Arch Linux"*), promoting it to the active candidate pool.

### Multi-Hop Linking (`S5_MULTIHOP`)
When a candidate memory contains bidirectional `related_memory_ids` (e.g. dog allergy linked to dog breed, or microservice port linked to mTLS authentication), the engine automatically pulls the related memory into the scoring pipeline, ensuring both halves of the distributed fact are recalled.

---

## 5. Provenance & Observability

Every retrieval event writes full diagnostic telemetry to SQLite:
- `query`: The user question.
- `memory_id`: The recalled memory ID.
- `similarity_score`: Raw cosine similarity.
- `final_score`: Computed multi-factor score.
- `retrieval_rank`: Ordinal rank in prompt context.
- `reason`: Human-readable justification.
- `breakdown`: Granular JSON dictionary of all weight components.
