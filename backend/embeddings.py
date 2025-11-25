# backend/embeddings.py
from sentence_transformers import SentenceTransformer
import numpy as np
from functools import lru_cache

# Use a small, fast embedding model. Replace with a larger one for better quality.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def get_embedder():
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return model

def embed_texts(texts):
    """
    texts: list[str]
    returns: numpy.ndarray shape (len(texts), dim)
    """
    model = get_embedder()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings.astype(np.float32)
