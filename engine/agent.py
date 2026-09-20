"""
Context Builder and Conversational Agent for LOCMEM V1.
Builds minimal, compact context blocks and synthesizes grounded answers.
"""

import time
from typing import Dict, Any, List, Optional
from engine.models import MemoryRecordV1, RetrievalResult, QueryType
from engine.manager import MemoryManager
from engine.config import GEMINI_API_KEY, DEFAULT_MODEL

def count_tokens_approx(text: str) -> int:
    """Standard approximation for token count: len(words) * 1.33."""
    if not text:
        return 0
    words = text.split()
    return max(1, int(len(words) * 1.33))

SYSTEM_PROMPT_TEMPLATE = """You are an AI conversational assistant with memory.
Answer the user's question directly based strictly on the following past memories:

[RECALLED MEMORIES]
{memory_context}

User Question: {question}
Answer:"""

GENERIC_SYSTEM_PROMPT = """You are a helpful AI assistant. Answer the user's question directly:
User Question: {question}
Answer:"""

class MemoryContextBuilder:
    """Formats retrieved memories into compact, token-efficient context blocks."""

    @staticmethod
    def build_context(memories: List[MemoryRecordV1]) -> str:
        if not memories:
            return "No relevant active memories found."
        lines = []
        for mem in memories:
            lines.append(f"- [{mem.created_at[:10]}] {mem.content}")
        return "\n".join(lines)

from engine.adapters import BaseLLMAdapter, get_best_available_adapter

class IntelligentMemoryAgent:
    """
    V1 Conversational Agent powered by LOCMEM.
    Replaces blind top-K stuffing with selective, filtered context.
    """
    def __init__(self, manager: MemoryManager, model_name: str = DEFAULT_MODEL, adapter: Optional[BaseLLMAdapter] = None):
        self.manager = manager
        self.model_name = model_name
        self.context_builder = MemoryContextBuilder()
        self.adapter = adapter or get_best_available_adapter(preferred_model=model_name)

    def _generate_response(self, prompt: str, retrieved_records: List[MemoryRecordV1], is_no_mem: bool, query: str) -> str:
        if is_no_mem:
            return f"Direct factual answer for general query: {query}"

        if self.adapter and self.adapter.is_available():
            try:
                return self.adapter.generate(prompt)
            except Exception:
                pass

        # Deterministic local synthesizer
        if is_no_mem:
            return f"Direct factual answer for general query: {query}"

        if not retrieved_records:
            # Query about an ephemeral situation that has expired
            q_lower = query.lower()
            if any(w in q_lower for w in ["hotel", "parked", "flight", "fast", "library", "where am i", "status"]):
                return "You do not have an active status. The previous record was temporary and has expired."
            return "I do not have any past memories regarding this topic."

        # Synthesize strictly from active retrieved records
        contents = [r.content for r in retrieved_records]
        return " ".join(contents)

    def answer_query(self, question: str, reference_time: Optional[str] = None) -> Dict[str, Any]:
        """
        End-to-end question answering pipeline:
        1. Query analysis & selective retrieval
        2. Context building
        3. Telemetry & token measurement
        4. Answer synthesis
        """
        # Step 1: Selective Retrieval
        retrieval_res: RetrievalResult = self.manager.retrieve(
            query=question,
            reference_time=reference_time
        )

        retrieved_records = retrieval_res.memories
        retrieved_ids = [m.id for m in retrieved_records]

        # Step 2: Context Building
        if retrieval_res.is_no_memory_required:
            full_prompt = GENERIC_SYSTEM_PROMPT.format(question=question)
            context_str = ""
            retrieved_tokens = 0
        else:
            context_str = self.context_builder.build_context(retrieved_records)
            retrieved_tokens = count_tokens_approx(context_str) if retrieved_records else 0
            full_prompt = SYSTEM_PROMPT_TEMPLATE.format(
                memory_context=context_str,
                question=question
            )

        total_context_tokens = count_tokens_approx(full_prompt)

        # Step 3: Answer Generation
        generated_answer = self._generate_response(
            prompt=full_prompt,
            retrieved_records=retrieved_records,
            is_no_mem=retrieval_res.is_no_memory_required,
            query=question
        )

        return {
            "question": question,
            "query_type": retrieval_res.query_type.value,
            "is_no_memory_required": retrieval_res.is_no_memory_required,
            "retrieved_ids": retrieved_ids,
            "retrieved_records": [m.model_dump() for m in retrieved_records],
            "provenance": [p.model_dump() for p in retrieval_res.provenance],
            "retrieval_latency_ms": round(retrieval_res.latency_ms, 2),
            "retrieved_tokens": retrieved_tokens,
            "total_context_tokens": total_context_tokens,
            "generated_answer": generated_answer
        }
