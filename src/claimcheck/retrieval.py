"""Evidence retrievers: TF-IDF, dense (sentence-transformers) and a hybrid of the two."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _minmax(scores: np.ndarray) -> np.ndarray:
    lo = scores.min(axis=1, keepdims=True)
    hi = scores.max(axis=1, keepdims=True)
    return (scores - lo) / np.where(hi > lo, hi - lo, 1.0)


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, pool: list[str]):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform(pool)

    def scores(self, queries: list[str]) -> np.ndarray:
        return (self.vec.transform(queries) @ self.matrix.T).toarray()


class DenseRetriever:
    name = "minilm"

    def __init__(self, pool: list[str], model_name: str = DENSE_MODEL, cache: str | None = None):
        """cache: optional .npy path to reuse pool embeddings between runs."""
        import os

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        if cache and os.path.exists(cache):
            self.matrix = np.load(cache)
        if not (cache and os.path.exists(cache)) or len(self.matrix) != len(pool):
            self.matrix = self._encode(pool)
            if cache:
                np.save(cache, self.matrix)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True)

    def scores(self, queries: list[str]) -> np.ndarray:
        return self._encode(queries) @ self.matrix.T


class HybridRetriever:
    """Weighted sum of per-query min-max normalised TF-IDF and dense scores."""

    name = "hybrid"

    def __init__(self, sparse: TfidfRetriever, dense: DenseRetriever, alpha: float = 0.5):
        self.sparse, self.dense, self.alpha = sparse, dense, alpha

    def scores(self, queries: list[str]) -> np.ndarray:
        return self.alpha * _minmax(self.dense.scores(queries)) + (1 - self.alpha) * _minmax(
            self.sparse.scores(queries)
        )


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, idx, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)


def recall_at_k(ranked: np.ndarray, gold: list[set[int]], k: int) -> tuple[float, float]:
    """Return (recall@k, hit@k) averaged over queries.

    recall@k: share of a claim's gold evidence sentences found in the top k.
    hit@k: share of claims with at least one gold sentence in the top k.
    """
    recalls, hits = [], []
    for row, g in zip(ranked[:, :k], gold):
        found = len(g & set(row.tolist()))
        recalls.append(found / len(g))
        hits.append(found > 0)
    return float(np.mean(recalls)), float(np.mean(hits))
