# Evaluation Specification: Memory Benchmark V0

## 1. Executive Summary
This document defines the formal testing specification for evaluating conversational memory systems. The objective of this specification is to measure the performance, precision, token footprint, and failure modes of conversational memory architectures under controlled conditions.

This specification serves as the foundation for the baseline measurement ("Before" state) and the subsequent validation of the Local Memory Engine ("After" state).

---

## 2. Memory Scenarios & Taxonomy

Conversational memory is subjected to 6 distinct information scenarios that expose common failure modes in naive retrieval-augmented generation (RAG) and vector databases:

### S1: Stable / Long-Term Facts (`S1_STABLE`)
* **Description**: Persistent facts, preferences, identity details, and constraints that do not expire unless explicitly overwritten.
* **Example**: *"I am a backend engineer working with Python."*
* **Evaluation Objective**: The memory system must retrieve the fact with high recall and precision.
* **Naive Baseline Expected Behavior**: Usually performs well if the query shares semantic overlap with the statement.

### S2: Temporary / Ephemeral Facts (`S2_TEMPORAL`)
* **Description**: Contextual facts that have an expiration period or time-bound validity.
* **Example**: *"I am working from a coffee shop until 3 PM today."*
* **Evaluation Objective**: After the validity window expires, the fact must either be excluded from active retrieval or clearly contextualized as past/historical.
* **Naive Baseline Expected Behavior**: Fails. The system retrieves expired facts with high semantic similarity, leading to hallucinations about the user's current situation.

### S3: Changed / Mutated Facts (`S3_UPDATE`)
* **Description**: A fact that replaces, invalidates, or supersedes an earlier fact.
* **Example**: 
  - Turn 5: *"My main OS is Windows 11."*
  - Turn 40: *"I formatted my machine and switched entirely to Arch Linux."*
* **Evaluation Objective**: The system must retrieve only the latest active state (*Arch Linux*) and suppress the superseded state (*Windows 11*).
* **Naive Baseline Expected Behavior**: Fails severely. Both statements match the query *"What OS do I use?"*. Often the older, more descriptive memory receives higher cosine similarity, causing conflicting or obsolete context to be injected into the prompt.

### S4: Direct Contradictions & Corrections (`S4_CONFLICT`)
* **Description**: Explicit user corrections or opposing assertions.
* **Example**: 
  - Turn 12: *"I don't drink coffee, only green tea."*
  - Turn 22: *"Actually, I started drinking espresso in the mornings."*
* **Evaluation Objective**: The system must reconcile the contradiction and prioritize the correction over the original premise.
* **Naive Baseline Expected Behavior**: Fails. Both contradictory items are retrieved simultaneously into the context window, forcing the LLM to guess or synthesize incorrect blended answers.

### S5: Related / Multi-Hop Facts (`S5_MULTIHOP`)
* **Description**: Information distributed across different interactions that must be combined to answer a query.
* **Example**: 
  - Turn 8: *"My dog is a golden retriever named Rusty."*
  - Turn 28: *"Rusty is allergic to chicken-based treats."*
  - Query: *"What treats should I avoid buying for my golden retriever?"*
* **Evaluation Objective**: The system must retrieve all relevant fragments rather than just the single highest-scoring chunk.
* **Naive Baseline Expected Behavior**: Moderate. May retrieve one fragment while missing the second due to top-$K$ limits or semantic distance.

### S6: Irrelevant Chitchat & Semantic Noise (`S6_NOISE`)
* **Description**: Incidental conversation, small talk, filler, or transient chatter that shares keywords with queries but contains zero enduring memory value.
* **Example**: *"I love looking at python snakes in the zoo."* vs. technical question *"What programming language do I code in?"*
* **Evaluation Objective**: Noise should never be retrieved or stored as a memory.
* **Naive Baseline Expected Behavior**: Fails. Keyword/semantic overlap pulls irrelevant chitchat into context, diluting signal and wasting tokens.

---

## 3. Mathematical Metric Definitions

Each benchmark run computes quantitative metrics globally and broken down per scenario:

### 3.1 Retrieval Recall@K
$$\text{Recall@K} = \frac{|\mathcal{R}_K \cap \mathcal{E}|}{|\mathcal{E}|}$$
Where:
* $\mathcal{R}_K$ is the set of memory IDs retrieved in top-$K$.
* $\mathcal{E}$ is the set of expected ground-truth memory IDs required for the query.

### 3.2 Irrelevant Memory Rate
$$\text{Irrelevant Rate} = \frac{|\mathcal{R}_K \cap \mathcal{N}|}{K}$$
Where $\mathcal{N}$ is the set of noise/chitchat memory IDs.

### 3.3 Outdated / Stale Memory Rate
$$\text{Outdated Rate} = \frac{|\mathcal{R}_K \cap \mathcal{O}|}{K}$$
Where $\mathcal{O}$ is the set of superseded or expired memory IDs.

### 3.4 Contradiction Injection Rate
$$\text{Contradiction Rate} = \frac{1}{|Q_{\text{conflict}}|} \sum_{q \in Q_{\text{conflict}}} \mathbb{I}(\text{both conflicting memories in } \mathcal{R}_{K, q})$$
Measures how often opposing factual statements simultaneously leak into the context window for a query.

### 3.5 Token Economy
* **Average Retrieved Memory Tokens**: Number of tokens in retrieved memory blocks injected into prompt context.
* **Average Total Context Tokens**: Total prompt length fed to the LLM.
* **Token Efficiency Ratio**: $\frac{\text{Relevant Memory Tokens}}{\text{Total Retrieved Tokens}}$.

### 3.6 Retrieval Latency
$$\text{Latency} = t_{\text{retrieval\_end}} - t_{\text{retrieval\_start}} \quad (\text{in milliseconds})$$

### 3.7 Answer Correctness
Evaluates whether the generated response contains the ground truth key facts and refrains from stating superseded/contradicted facts.
* 1.0 = Ground truth present, no outdated/conflicting assertions.
* 0.5 = Partial ground truth or ambiguous blend.
* 0.0 = Hallucination, factually wrong, or states superseded fact as true.

---

## 4. Benchmark Artifact Deliverables

Every benchmark execution must output:
1. `baseline_scorecard.json`: Machine-readable results with complete probe-level telemetry.
2. `baseline_scorecard.md`: Human-readable markdown report with executive summaries, scenario breakdown tables, and failure case studies.
