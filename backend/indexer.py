# backend/indexer.py
import faiss
import os
import json
import numpy as np
from typing import List, Tuple
from embeddings import embed_texts

INDEX_DIR = os.path.join(os.path.dirname(__file__), "models")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")

os.makedirs(INDEX_DIR, exist_ok=True)

class FaissIndexer:
    def __init__(self, dim: int = None):
        self.index = None
        self.dim = dim
        self.metadata = []  # list of dicts {id:int, text:str, source:str}
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self._load()

    def _load(self):
        self.index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.dim = self.index.d

    def _save(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def build(self, texts: List[str], sources: List[str]=None):
        """
        Build a new index from scratch.
        texts: list of document chunks
        sources: optional list with same length describing source file or url
        """
        emb = embed_texts(texts)
        self.dim = emb.shape[1]
        # use IndexFlatIP with normalized embeddings (cosine via dot)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(emb)
        self.metadata = []
        for i, t in enumerate(texts):
            meta = {"id": i, "text": t, "source": (sources[i] if sources else "")}
            self.metadata.append(meta)
        self._save()

    def add(self, texts: List[str], sources: List[str]=None):
        """
        Append new texts to existing index.
        """
        emb = embed_texts(texts)
        if self.index is None:
            self.dim = emb.shape[1]
            self.index = faiss.IndexFlatIP(self.dim)
        base_id = len(self.metadata)
        self.index.add(emb)
        for i, t in enumerate(texts):
            meta = {"id": base_id + i, "text": t, "source": (sources[i] if sources else "")}
            self.metadata.append(meta)
        self._save()

    def search(self, query: str, top_k: int = 5) -> List[Tuple[dict, float]]:
        """
        Return top_k (metadata, score) for the query.
        """
        if self.index is None or len(self.metadata) == 0:
            return []

        q_emb = embed_texts([query])  # shape (1, dim)
        scores, ids = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(ids[0], scores[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append((meta, float(score)))
        return results

    def count(self):
        return len(self.metadata)


# Singleton indexer for the app
_indexer = None

def get_indexer():
    global _indexer
    if _indexer is None:
        _indexer = FaissIndexer()
    return _indexer
