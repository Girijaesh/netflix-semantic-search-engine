"""
Netflix Semantic Search Engine  –  main entry point.

Run:
    python src/main.py

The script loads the Netflix dataset, builds (or loads cached)
sentence embeddings, and lets you search for movies / shows
using plain English queries.
"""

import sys
from pathlib import Path

import pandas as pd

# Make sure sibling modules are importable when running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import ensure_directories, validate_dataset, print_banner
from embedder import (
    load_embedding_model,
    build_search_text,
    generate_embeddings,
    save_embeddings,
    load_embeddings,
)
from search import embed_query, semantic_search, format_results


# ------------------------------------------------------------------ #
#  Paths
# ------------------------------------------------------------------ #

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "netflix_titles.csv"
EMBEDDINGS_PATH = BASE_DIR / "artifacts" / "embeddings.npy"


# ------------------------------------------------------------------ #
#  Main workflow
# ------------------------------------------------------------------ #

def main():
    print_banner("Netflix Semantic Search Engine")

    # 1. Validate dataset
    print("Step 1 — Checking dataset ...")
    validate_dataset(DATA_PATH)
    print(f"  Found dataset at {DATA_PATH}\n")

    # 2. Load data
    print("Step 2 — Loading Netflix titles ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df)} titles.\n")

    # 3. Prepare search text
    print("Step 3 — Building searchable text ...")
    texts = build_search_text(df)
    print(f"  Created search text for {len(texts)} entries.\n")

    # 4. Load model
    print("Step 4 — Preparing embedding model ...")
    model = load_embedding_model()

    # 5. Generate or load cached embeddings
    print("Step 5 — Embeddings ...")
    ensure_directories(EMBEDDINGS_PATH.parent)

    if EMBEDDINGS_PATH.exists():
        embeddings = load_embeddings(str(EMBEDDINGS_PATH))
        # Rebuild if the cached file doesn't match the current dataset
        if embeddings.shape[0] != len(df):
            print("  Cache size mismatch — regenerating embeddings ...")
            embeddings = generate_embeddings(texts, model)
            save_embeddings(embeddings, str(EMBEDDINGS_PATH))
    else:
        embeddings = generate_embeddings(texts, model)
        save_embeddings(embeddings, str(EMBEDDINGS_PATH))

    print()

    # 6. Interactive search loop
    print_banner("Ready to Search")
    print("Type a natural-language query and press Enter.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("Enter your search query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query or query.lower() in ("quit", "exit"):
            print("\nThanks for searching — see you next time!")
            break

        # Embed & search
        query_vec = embed_query(query, model)
        results = semantic_search(query_vec, embeddings, df, top_k=5)

        # Display
        print(f"\nTop 5 semantic matches for: \"{query}\"\n")
        format_results(results)


if __name__ == "__main__":
    main()
