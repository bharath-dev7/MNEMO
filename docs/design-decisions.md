# LOCMEM V1 Design Decisions & Trade-Offs

This document records the foundational architectural decisions, rationale, and explicit trade-offs made during the development of LOCMEM V1.

---

## 1. Local SQLite over External Vector/Graph Databases

### Decision
Store all structured attributes, embeddings, relationship links, and provenance in a local SQLite file (`locmem_v1.db`). Avoid heavy external databases (Pinecone, Qdrant, Neo4j, Milvus).

### Rationale
- **Zero External Dependencies**: Operates offline, with zero network latency, authentication tokens, or cloud costs.
- **Inspectability**: Developers can inspect, query, debug, and backup the entire memory state with standard SQL tools.
- **Atomic Consistency**: Relational links (supersedes, conflicts, multi-hop) are transactionally consistent with vector embeddings.
- **Scale-Appropriate**: For individual conversational agents handling thousands of facts, SQLite provides microsecond query latency.

---

## 2. Non-Destructive Supersession vs In-Place Overwrites

### Decision
When an incoming memory invalidates an existing memory (e.g. switching from Windows to Linux), the old record is marked `SUPERSEDED` with a bidirectional link (`old.superseded_by = new.id`, `new.supersedes = old.id`), rather than being deleted or updated in place.

### Rationale
- **Epistemic Traceability**: In conversation, users often ask historical questions ("What was my operating system before Linux?"). If the old fact is overwritten, the system suffers from permanent amnesia regarding past state.
- **Auditing**: Allows developers to trace why the engine made a transition and when the user's situation changed.

---

## 3. Hybrid Candidate Retrieval (Vector + Lexical Entity Keys)

### Decision
Combine dense vector cosine similarity with lexical entity matching and graph traversal.

### Rationale
- Pure vector search often suffers from semantic drift or vocabulary mismatches (e.g. "OS" vs "operating system").
- Lexical matching ensures that when a specific entity or topic is referenced, candidate memories covering that entity are never omitted from the candidate pool.
- Supersession traversal guarantees that if a query matches an older superseded memory, its active replacement is automatically brought into consideration.

---

## 4. Conservative Conflict Resolution

### Decision
When contradictory statements appear without unambiguous correction markers ("Actually, ...", "In fact, ...") or clear chronological sequence, LOCMEM V1 flags both statements as `CONFLICTED` rather than guessing or deleting one.

### Rationale
- AI systems should **never fabricate certainty**.
- In ambiguous cases, presenting the ambiguity or withholding contradictory assertions prevents hallucinated answers.

---

## 5. Model-Agnostic Context Builder & Deterministic Embedder

### Decision
Implement a local deterministic subword n-gram embedder with L2 normalization as the default, while providing pluggable Gemini API embeddings.

### Rationale
- **Scientific Reproducibility**: Ensures benchmark measurements are 100% reproducible across different runs and developer machines without flaky network errors or API quota limits.
- **Model Agnostic**: LOCMEM V1 functions as a pure memory substrate that can supply clean context to any downstream model (Gemini, Claude, local open-source LLMs).
