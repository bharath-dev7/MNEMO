# Memory Lifecycle in LOCMEM V1

## 1. Lifecycle States

Every memory item stored in LOCMEM V1 exists in one of five formal lifecycle states:

```
              [New Information]
                      │
              Memory-Worthiness Gate
               ├── DISCARD ──────────────► [ ARCHIVED ]
               │
               ├── TEMPORARY ────────────► [ ACTIVE (Time-bound) ]
               │                                  │
               │                            Validity window lapses
               │                                  │
               │                                  ▼
               │                            [ EXPIRED ]
               │
               └── KEEP ─────────────────► [ ACTIVE ]
                                                  │
                                            Newer fact updates/contradicts
                                                  │
                                                  ▼
                                            [ SUPERSEDED ]
                                                  │
                                     (or [ CONFLICTED ] if uncertain)
```

### State Definitions

| State | Retrievable for CURRENT Queries? | Retrievable for HISTORICAL Queries? | Description |
| :--- | :---: | :---: | :--- |
| **`ACTIVE`** | **Yes** | **Yes** | Authoritative current state of facts, preferences, and relationships. |
| **`SUPERSEDED`** | **No** | **Yes** | An obsolete fact replaced by a newer assertion. Retains bidirectional link to successor. |
| **`EXPIRED`** | **No** | **Yes** | A temporary fact whose expiration timestamp has lapsed. |
| **`ARCHIVED`** | **No** | **No** | Chatter, filler, or incidental noise preserved only for developer inspection/auditing. |
| **`CONFLICTED`** | **Suppressed** | **Yes** | Unresolved contradictory assertions flagged for epistemic caution. |

---

## 2. Ingestion Pipeline Stages

When an utterance or document enters LOCMEM V1, it traverses a deterministic 7-stage pipeline:

1. **Normalization**: Whitespace compaction, character sanitization, and unicode normalization.
2. **Classification & Gating**: The `MemoryGate` evaluates whether the utterance contains persistent value (`KEEP`), time-bound situation (`TEMPORARY`), or small talk (`DISCARD`).
3. **Temporal Assignment**: Extracts `valid_from` and `valid_until`. If temporary, an expiration window (default 1–3 days) is assigned.
4. **Vector Embedding**: Projects text using the local subword TF-IDF projector or Gemini embedding API.
5. **Related Memory Discovery**: Queries active memories by cosine similarity and lexical fact keys.
6. **State & Conflict Resolution**:
   - Detects mutations: if updating an existing active fact, sets `old.status = SUPERSEDED`, `old.superseded_by = new.id`, `new.supersedes = old.id`.
   - Detects contradictions: resolves corrective assertions to supersede older statements; marks ambiguous assertions as `CONFLICTED`.
7. **SQLite Persistence**: Stores the record, embedding vector BLOB, and relational links.

---

## 3. Historical Traceability & Auditing

LOCMEM V1 adheres to a strict **non-destructive persistence policy**:
- Outdated memories are **never physically deleted**.
- When fact $B$ supersedes fact $A$, both records remain in SQLite.
- Developers can inspect the full mutation lineage:
  ```
  [mem_001: Windows 11] ──superseded_by──► [mem_045: Arch Linux]
  ```
- Queries specifying historical context ("What was my OS before Linux?") seamlessly retrieve superseded facts using historical scoring weights.
