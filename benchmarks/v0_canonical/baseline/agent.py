"""
Naive Baseline Conversational Agent.
Performs blind top-K memory retrieval and direct context-stuffing into the LLM prompt.
"""

import time
from typing import Dict, Any, List
from bemchmarkV0.baseline.sqlite_store import SQLiteVectorStore
from bemchmarkV0.baseline.embedder import BaseEmbedder
from bemchmarkV0.eval_spec.metrics import count_tokens_approx
from bemchmarkV0.config import GEMINI_API_KEY, DEFAULT_MODEL

SYSTEM_PROMPT_TEMPLATE = """You are an AI conversational assistant with memory.
Answer the user's question directly based on the following past memories retrieved from user conversations:

[RECALLED MEMORIES]
{memory_context}

User Question: {question}
Answer:"""

class NaiveBaselineAgent:
    def __init__(self, store: SQLiteVectorStore, embedder: BaseEmbedder, top_k: int = 5):
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.llm_client = None

        if GEMINI_API_KEY:
            try:
                from google import genai
                self.llm_client = genai.Client(api_key=GEMINI_API_KEY)
            except Exception:
                self.llm_client = None

    def _generate_llm_response(self, prompt: str, retrieved_memories: List[str]) -> str:
        """Generates answer using Gemini API if configured, otherwise deterministic synthesis."""
        if self.llm_client:
            try:
                response = self.llm_client.models.generate_content(
                    model=DEFAULT_MODEL,
                    contents=prompt
                )
                return response.text.strip()
            except Exception as e:
                # Fallback to local synthesis if API fails or rate-limited
                pass

        # Deterministic local synthesizer simulating naive LLM behavior on top-K stuffed context:
        # A naive LLM answers from the memories stuffed in front of it.
        # If conflicting or outdated facts are both present, it concatenates or reflects them.
        if not retrieved_memories:
            return "I do not have any past memories regarding this topic."

        # Synthesize answer directly from retrieved content
        combined_points = " Based on your previous statements: " + " Also, ".join(retrieved_memories)
        return combined_points

    def answer_query(self, question: str) -> Dict[str, Any]:
        """
        Executes naive baseline conversational loop:
        1. Vectorize query.
        2. Top-K cosine similarity retrieval (records latency).
        3. Stuffs all retrieved memories into context prompt.
        4. Calculates token metrics.
        5. Generates LLM response.
        """
        # Step 1 & 2: Embed and Retrieve with latency timer
        t_start = time.perf_counter()
        query_vector = self.embedder.embed_text(question)
        retrieval_results = self.store.search(query_vector, top_k=self.top_k)
        t_end = time.perf_counter()

        retrieval_latency_ms = (t_end - t_start) * 1000.0

        retrieved_records = [rec for rec, sim in retrieval_results]
        retrieved_ids = [rec.id for rec in retrieved_records]
        retrieved_texts = [f"[{rec.timestamp}] {rec.content}" for rec in retrieved_records]

        # Step 3: Format Context Block
        if retrieved_texts:
            memory_context_str = "\n".join(f"- {txt}" for txt in retrieved_texts)
        else:
            memory_context_str = "No past memories found."

        # Step 4: Token metrics
        retrieved_tokens = count_tokens_approx(memory_context_str)
        full_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            memory_context=memory_context_str,
            question=question
        )
        total_context_tokens = count_tokens_approx(full_prompt)

        # Step 5: Generate answer
        generated_answer = self._generate_llm_response(full_prompt, [r.content for r in retrieved_records])

        return {
            "question": question,
            "retrieved_ids": retrieved_ids,
            "retrieved_records": [r.model_dump() for r in retrieved_records],
            "retrieval_latency_ms": round(retrieval_latency_ms, 2),
            "retrieved_tokens": retrieved_tokens,
            "total_context_tokens": total_context_tokens,
            "full_prompt": full_prompt,
            "generated_answer": generated_answer
        }
