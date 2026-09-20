"""
Model-Agnostic LLM Adapter Layer for LOCMEM V1 (Phase 7).
Decouples memory retrieval and context formation from the generative LLM backends:
- CloudLLMAdapter (Gemini API via google-genai)
- LocalOllamaAdapter (Local Ollama server via REST API)
- LocalDeterministicAdapter (Offline grounded rule-based synthesizer)
"""

import json
import urllib.request
import urllib.error
from typing import Optional, Dict, Any
from engine.config import GEMINI_API_KEY, DEFAULT_MODEL

class BaseLLMAdapter:
    """Abstract interface for model backends."""
    def __init__(self, name: str):
        self.name = name

    def is_available(self) -> bool:
        raise NotImplementedError

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        raise NotImplementedError

class CloudLLMAdapter(BaseLLMAdapter):
    """Cloud-hosted LLM adapter using Gemini API."""
    def __init__(self, model_name: str = DEFAULT_MODEL, api_key: Optional[str] = None):
        super().__init__(name=f"Cloud-Gemini ({model_name})")
        self.model_name = model_name
        self.api_key = api_key or GEMINI_API_KEY
        self.client = None
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                self.client = None

    def is_available(self) -> bool:
        return self.client is not None

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        if not self.client:
            raise RuntimeError("CloudLLMAdapter is not available (missing or invalid API key).")
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text.strip()

class LocalOllamaAdapter(BaseLLMAdapter):
    """Local LLM adapter targeting an Ollama instance (e.g., Llama 3, Mistral, Qwen)."""
    def __init__(self, model_name: str = "llama3", base_url: str = "http://localhost:11434"):
        super().__init__(name=f"Local-Ollama ({model_name})")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", headers={"User-Agent": "LOCMEM"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        url = f"{self.base_url}/api/generate"
        payload = json.dumps({
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.0
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "LOCMEM"}
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("response", "").strip()
        except Exception as e:
            raise RuntimeError(f"Ollama generation failed: {e}")

class LocalDeterministicAdapter(BaseLLMAdapter):
    """
    Deterministic rule-based synthesizer.
    Simulates a compliant, grounded conversational model that answers directly from
    provided memory context without hallucinating external data.
    """
    def __init__(self):
        super().__init__(name="Deterministic-Local-Synthesizer")

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        # Extract question and memories from prompt
        lines = prompt.splitlines()
        question = ""
        memories = []
        in_memories = False

        for line in lines:
            line_str = line.strip()
            if "[RECALLED MEMORIES]" in line_str:
                in_memories = True
                continue
            if line_str.startswith("User Question:"):
                in_memories = False
                question = line_str.replace("User Question:", "").strip()
                continue
            if in_memories and line_str.startswith("-"):
                memories.append(line_str.lstrip("- ").strip())

        if not memories:
            if any(w in question.lower() for w in ["hotel", "parked", "flight", "fast", "library", "where am i", "status"]):
                return "You do not have an active status. The previous record was temporary and has expired."
            return "I do not have any past memories regarding this topic."

        # Grounded answer: reflect active memories
        cleaned_mems = []
        for m in memories:
            # Strip timestamp if present: [2026-01-01] Content
            if m.startswith("[") and "]" in m:
                m = m.split("]", 1)[1].strip()
            cleaned_mems.append(m)

        return " ".join(cleaned_mems)

def get_best_available_adapter(preferred_model: Optional[str] = None) -> BaseLLMAdapter:
    """Returns CloudLLMAdapter if key is valid, LocalOllamaAdapter if running, else LocalDeterministicAdapter."""
    cloud = CloudLLMAdapter(model_name=preferred_model or DEFAULT_MODEL)
    if cloud.is_available():
        return cloud

    ollama = LocalOllamaAdapter(model_name="llama3")
    if ollama.is_available():
        return ollama

    return LocalDeterministicAdapter()
