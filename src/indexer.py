"""Build FAISS dense index and BM25 sparse index."""
import json
import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import faiss

from src.config import DATA_DIR, INDEX_DIR, EMBED_MODEL, DEVICE


def load_corpus():
    corpus = []
    with open(DATA_DIR / "corpus.jsonl") as f:
        for line in f:
            corpus.append(json.loads(line))
    return corpus


def build_faiss(corpus: list[dict]):
    """Encode all sentences and build FAISS IVF index."""
    model = SentenceTransformer(EMBED_MODEL, device=DEVICE)
    texts = [item["text"] for item in corpus]
    print(f"Encoding {len(texts)} sentences ...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = embeddings.astype(np.float32)

    dim = embeddings.shape[1]
    n = len(corpus)
    # IVF: ~sqrt(n) centroids, at least 50
    nlist = max(50, int(np.sqrt(n)))
    quantizer = faiss.IndexFlatIP(dim)  # inner product (cosine for normalized vecs)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist)
    index.train(embeddings)
    index.add(embeddings)
    return index, embeddings


def build_bm25(corpus: list[dict]):
    """Build BM25 index over whitespace-tokenized sentences."""
    tokenized = [item["text"].lower().split() for item in corpus]
    return BM25Okapi(tokenized)


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    print(f"Loaded {len(corpus)} sentences")

    # FAISS
    index, embeddings = build_faiss(corpus)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    np.save(INDEX_DIR / "embeddings.npy", embeddings)
    print(f"FAISS index saved ({index.ntotal} vectors)")

    # BM25
    bm25 = build_bm25(corpus)
    with open(INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print("BM25 index saved")


if __name__ == "__main__":
    main()
