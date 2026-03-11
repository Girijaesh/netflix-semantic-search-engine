"""
Search module for the Netflix Semantic Search Engine.

Takes a user query, embeds it with the same sentence-transformer
model used for the dataset, computes cosine similarity, and
returns the top-k most relevant Netflix titles.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from utils import print_result


# ------------------------------------------------------------------ #
#  Query embedding
# ------------------------------------------------------------------ #

def embed_query(query, model):
    """Encode a single query string into a dense vector."""
    return model.encode([query])


# ------------------------------------------------------------------ #
#  Semantic search
# ------------------------------------------------------------------ #

def semantic_search(query_embedding, dataset_embeddings, df, top_k=5):
    """
    Compute cosine similarity between the query vector and every
    dataset vector, then return the top-k rows with their scores.
    """
    similarities = cosine_similarity(query_embedding, dataset_embeddings)[0]

    # Indices of the top-k highest similarities
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        row = df.iloc[idx].to_dict()
        row["similarity_score"] = float(similarities[idx])
        results.append(row)

    return results


# ------------------------------------------------------------------ #
#  Display
# ------------------------------------------------------------------ #

def format_results(results):
    """Pretty-print a list of search results to the console."""
    for rank, item in enumerate(results, start=1):
        print_result(rank, item, item["similarity_score"])
