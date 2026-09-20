# LOCMEM Benchmark V0 (`bemchmarkV0`)

Reproducible, controlled benchmark environment designed to empirically measure the baseline performance and failure modes of conversational memory systems before building the intelligent Local Memory Engine.

---

## Directory Architecture

```
bemchmarkV0/
├── config.py                     # Global paths, parameters, embedding dimensions, top-K
├── eval_spec/
│   ├── specification.md          # Formal evaluation criteria, scenario definitions & metrics
│   └── metrics.py                # Mathematical metric calculations & aggregation functions
├── data/
│   ├── schema.py                 # Pydantic data schemas for MemoryRecord & GroundTruthProbe
│   ├── generator.py              # Deterministic generator (600 memory records, 120 test probes)
│   ├── memories.json             # Generated synthetic memory history (50 sessions)
│   └── ground_truth_probes.json  # 120 evaluation probes with expected/outdated IDs & answers
├── baseline/
│   ├── embedder.py               # Local deterministic subword vector embedder & Gemini adapter
│   ├── sqlite_store.py           # SQLite vector store with flat cosine top-K retrieval
│   └── agent.py                  # Naive conversational agent (blind top-K context-stuffing)
├── harness/
│   ├── runner.py                 # Automated test runner executing probes against baseline agent
│   └── reporter.py               # Scorecard compiler (JSON telemetry & formatted Markdown)
├── reports/
│   ├── baseline_scorecard.json   # Machine-readable evaluation results
│   └── baseline_scorecard.md     # Official human-readable baseline scorecard
└── run_benchmark.py              # CLI entry point to run everything end-to-end
```

---

## Quickstart

Run the benchmark suite end-to-end:

```powershell
python bemchmarkV0/run_benchmark.py
```

To force regeneration of the synthetic dataset or modify top-K:

```powershell
python bemchmarkV0/run_benchmark.py --regenerate-data --top-k 5
```

---

## Scenarios Evaluated

1. **`S1_STABLE` (Stable Facts)**: Long-term persistent facts (e.g. tech stack, job, location).
2. **`S2_TEMPORAL` (Temporary Facts)**: Time-limited context that should expire (e.g. hotel stays, gate numbers).
3. **`S3_UPDATE` (Mutated Facts)**: Facts that changed over time (e.g. Windows $\rightarrow$ Linux).
4. **`S4_CONFLICT` (Contradictions)**: Conflicting statements across turns (e.g. hates jazz $\rightarrow$ loves jazz).
5. **`S5_MULTIHOP` (Multi-Hop Facts)**: Multi-part facts distributed across different sessions.
6. **`S6_NOISE` (Noise Resistance)**: Casual chitchat with keyword overlap that should never be recalled.

---

## Baseline Telemetry Metrics

* **Recall@K & Precision@K**
* **Outdated Memory Rate**
* **Irrelevant Noise Rate**
* **Contradiction Injection Rate**
* **Answer Correctness Score**
* **Retrieval Latency (ms)**
* **Context & Retrieved Tokens Footprint**
