"""
Embedding module for the Netflix Semantic Search Engine.

Uses the sentence-transformers library (all-MiniLM-L6-v2) to
generate dense vector representations of the Netflix dataset
and supports caching embeddings to disk for faster restarts.
"""

import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

from utils import clean_text


# ------------------------------------------------------------------ #
#  Model loading
# ------------------------------------------------------------------ #

def load_embedding_model(model_name="all-MiniLM-L6-v2"):
    """Download (or load from cache) the sentence-transformer model."""
    print(f"  Loading embedding model: {model_name} ...")
    model = SentenceTransformer(model_name)
    print("  Model loaded successfully.\n")
    return model


# ------------------------------------------------------------------ #
#  Text preparation
# ------------------------------------------------------------------ #

def build_search_text(df):
    """
    Combine several columns into one searchable string per row.

    Fields used: title, type, director, listed_in, description.
    Missing values are silently dropped so the text stays clean.
    """
    texts = []
    for _, row in df.iterrows():
        parts = [
            clean_text(row.get("title", "")),
            clean_text(row.get("type", "")),
            clean_text(row.get("director", "")),
            clean_text(row.get("listed_in", "")),
            clean_text(row.get("description", "")),
        ]
        combined = " | ".join(p for p in parts if p)
        texts.append(combined)
    return texts


# ------------------------------------------------------------------ #
#  Embedding generation & caching
# ------------------------------------------------------------------ #

def generate_embeddings(texts, model, batch_size=128):
    """Encode a list of strings into dense vectors."""
    print(f"  Generating embeddings for {len(texts)} items "
          f"(batch size {batch_size}) ...")
    embeddings = model.encode(texts, batch_size=batch_size,
                              show_progress_bar=True)
    print("  Embeddings generated.\n")
    return np.array(embeddings)


def save_embeddings(embeddings, path):
    """Persist embeddings as a .npy file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings)
    print(f"  Embeddings saved to {path}")


def load_embeddings(path):
    """Load previously saved embeddings from disk."""
    embeddings = np.load(path)
    print(f"  Loaded cached embeddings from {path}  "
          f"(shape: {embeddings.shape})")
    return embeddings
