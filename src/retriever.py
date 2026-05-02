"""Retriever classes: Dense, Sparse, Hybrid + Reranker."""
import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
import faiss

from src.config import DATA_DIR, INDEX_DIR, EMBED_MODEL, RERANK_MODEL, DEVICE


class DenseRetriever:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL, device=DEVICE)
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.corpus = self._load_corpus()

    def _load_corpus(self):
        with open(DATA_DIR / "corpus.jsonl") as f:
            return [json.loads(line) for line in f]

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        q_emb = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.corpus):
                continue
            item = self.corpus[idx]
            results.append({
                "id": item["id"],
                "text": item["text"],
                "title": item["title"],
                "score": float(score),
            })
        return results


class SparseRetriever:
    def __init__(self):
        with open(INDEX_DIR / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.corpus = self._load_corpus()

    def _load_corpus(self):
        with open(DATA_DIR / "corpus.jsonl") as f:
            return [json.loads(line) for line in f]

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            item = self.corpus[idx]
            results.append({
                "id": item["id"],
                "text": item["text"],
                "title": item["title"],
                "score": float(scores[idx]),
            })
        return results


class HybridRetriever:
    """Dense (with optional query rewriting) + Sparse retrieval, merged and reranked."""

    def __init__(self):
        self.dense = DenseRetriever()
        self.sparse = SparseRetriever()
        self.reranker = CrossEncoder(RERANK_MODEL, device=DEVICE)

    def search(self, query: str, rewrite_variants: list[str] | None = None,
               top_k: int = 20, dense_k: int = 10, sparse_k: int = 10,
               use_bm25: bool = True, use_rerank: bool = True) -> list[dict]:
        # Collect candidates
        candidates = {}

        # Dense: original + rewrite variants
        queries = [query] + (rewrite_variants or [])
        for q in queries:
            for r in self.dense.search(q, top_k=dense_k):
                if r["id"] not in candidates:
                    candidates[r["id"]] = r

        # Sparse: original query only
        if use_bm25:
            for r in self.sparse.search(query, top_k=sparse_k):
                if r["id"] not in candidates:
                    candidates[r["id"]] = r

        if len(candidates) <= top_k:
            return list(candidates.values())

        items = list(candidates.values())

        if use_rerank:
            pairs = [(query, item["text"]) for item in items]
            scores = self.reranker.predict(pairs)
            for item, score in zip(items, scores):
                item["score"] = float(score)
            items.sort(key=lambda x: x["score"], reverse=True)

        return items[:top_k]
