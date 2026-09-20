"""
Embedding module for Memory Benchmark V0.
Provides a local deterministic vector embedder (using TF-IDF subword n-grams + L2 normalization)
with optional Gemini API embedding support.
"""

import os
import numpy as np
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from bemchmarkV0.config import GEMINI_API_KEY, EMBEDDING_DIM

class BaseEmbedder:
    def embed_text(self, text: str) -> np.ndarray:
        raise NotImplementedError
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

class LocalDeterministicEmbedder(BaseEmbedder):
    """
    Offline, deterministic vector embedder using subword n-gram TF-IDF and SVD/Random projection.
    Provides fast, reproducible cosine similarities without external API requirements.
    """
    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=2048,
            sublinear_tf=True
        )
        self.is_fitted = False
        # Projection matrix from 2048 -> dim
        rng = np.random.RandomState(42)
        self.projection_matrix = rng.randn(2048, dim)
        self.projection_matrix /= np.linalg.norm(self.projection_matrix, axis=0, keepdims=True)

    def fit(self, corpus: List[str]):
        """Fits vocabulary on corpus."""
        self.vectorizer.fit(corpus)
        self.is_fitted = True

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            # Fallback: fit on batch if not fitted
            self.vectorizer.fit(texts)
            self.is_fitted = True
            
        sparse_vecs = self.vectorizer.transform(texts).toarray()
        
        # Pad sparse_vecs if features < 2048
        if sparse_vecs.shape[1] < 2048:
            padded = np.zeros((sparse_vecs.shape[0], 2048), dtype=np.float32)
            padded[:, :sparse_vecs.shape[1]] = sparse_vecs
            sparse_vecs = padded
        elif sparse_vecs.shape[1] > 2048:
            sparse_vecs = sparse_vecs[:, :2048]

        # Project down to dim
        dense_proj = np.dot(sparse_vecs, self.projection_matrix)
        
        # L2 normalize
        norms = np.linalg.norm(dense_proj, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (dense_proj / norms).astype(np.float32)

class GeminiEmbedder(BaseEmbedder):
    """Gemini API embeddings using google-genai SDK."""
    def __init__(self, api_key: str = GEMINI_API_KEY):
        from google import genai
        self.client = genai.Client(api_key=api_key)

    def embed_text(self, text: str) -> np.ndarray:
        res = self.client.models.embed_content(
            model="text-embedding-004",
            contents=text
        )
        vec = np.array(res.embedding.values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / (norm if norm > 0 else 1.0)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        vectors = [self.embed_text(t) for t in texts]
        return np.vstack(vectors)

def get_default_embedder(fit_corpus: List[str] = None) -> BaseEmbedder:
    """Returns GeminiEmbedder if GEMINI_API_KEY is available and active, otherwise LocalDeterministicEmbedder."""
    if GEMINI_API_KEY:
        try:
            return GeminiEmbedder()
        except Exception:
            pass
    
    local = LocalDeterministicEmbedder()
    if fit_corpus:
        local.fit(fit_corpus)
    return local
