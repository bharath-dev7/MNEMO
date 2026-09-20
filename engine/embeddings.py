"""
Embeddings module for LOCMEM.
Provides a unified BaseEmbedder interface and standard implementations:
- LocalDeterministicEmbedder: Fast, offline, deterministic subword n-gram TF-IDF projection.
- LocalSemanticEmbedder: Pluggable wrapper for local transformer or ONNX models.
- GeminiEmbedder: High-accuracy cloud embeddings via google-genai.
"""

from typing import List, Optional, Any
import numpy as np

class BaseEmbedder:
    """Base interface for all LOCMEM embedding adapters."""
    def embed_text(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class LocalDeterministicEmbedder(BaseEmbedder):
    """
    Offline, deterministic vector embedder using subword n-gram TF-IDF and SVD/Random projection.
    Provides fast, reproducible cosine similarities without external model weights or internet.
    """
    def __init__(self, dim: int = 128):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.dim = dim
        self.vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2048,
            alternate_sign=False
        )
        self.is_fitted = True
        rng = np.random.RandomState(42)
        self.projection_matrix = rng.randn(2048, dim)
        self.projection_matrix /= np.linalg.norm(self.projection_matrix, axis=0, keepdims=True)

    def fit(self, corpus: List[str]):
        """Fits vocabulary on corpus (stateless in HashingVectorizer)."""
        self.is_fitted = True

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        sparse_vecs = self.vectorizer.transform(texts).toarray()
        
        if sparse_vecs.shape[1] < 2048:
            padded = np.zeros((sparse_vecs.shape[0], 2048), dtype=np.float32)
            padded[:, :sparse_vecs.shape[1]] = sparse_vecs
            sparse_vecs = padded
        elif sparse_vecs.shape[1] > 2048:
            sparse_vecs = sparse_vecs[:, :2048]

        dense_proj = np.dot(sparse_vecs, self.projection_matrix)
        norms = np.linalg.norm(dense_proj, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (dense_proj / norms).astype(np.float32)


class LocalSemanticEmbedder(BaseEmbedder):
    """
    Local semantic embedder using sentence-transformers or huggingface/onnxruntime if available.
    Falls back gracefully to LocalDeterministicEmbedder if sentence-transformers is not installed.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
        except ImportError:
            # Fallback to deterministic embedder
            self._fallback = LocalDeterministicEmbedder(dim=384)

    def embed_text(self, text: str) -> np.ndarray:
        if self._model is not None:
            vec = self._model.encode([text])[0]
            norm = np.linalg.norm(vec)
            return (vec / (norm if norm > 0 else 1.0)).astype(np.float32)
        return self._fallback.embed_text(text)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if self._model is not None:
            vecs = self._model.encode(texts)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return (vecs / norms).astype(np.float32)
        return self._fallback.embed_batch(texts)


class GeminiEmbedder(BaseEmbedder):
    """Gemini API embeddings using google-genai SDK."""
    def __init__(self, api_key: Optional[str] = None, model: str = "text-embedding-004"):
        import os
        from google import genai
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model
        self.client = genai.Client(api_key=self.api_key)

    def embed_text(self, text: str) -> np.ndarray:
        res = self.client.models.embed_content(
            model=self.model,
            contents=text
        )
        vec = np.array(res.embedding.values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        return (vec / (norm if norm > 0 else 1.0)).astype(np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        vectors = [self.embed_text(t) for t in texts]
        return np.vstack(vectors).astype(np.float32)


def get_default_embedder(fit_corpus: Optional[List[str]] = None) -> BaseEmbedder:
    """Returns local deterministic embedder by default for offline reproducibility."""
    embedder = LocalDeterministicEmbedder()
    if fit_corpus:
        embedder.fit(fit_corpus)
    return embedder
