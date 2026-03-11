# Netflix Semantic Search Engine

> Find the movies and shows you're *actually* thinking of — even when you can't remember the title.

---

## What Is This?

Traditional keyword search only works when you type the exact right words. If you search **"romantic high school comedy"**, a keyword engine won't find *To All the Boys I've Loved Before* because those specific words never appear in its listing.

**Semantic search fixes that.** It converts every Netflix title (and your query) into a dense numerical vector — called an *embedding* — that captures the **meaning** of the text, not just the surface words. Then it compares your query vector against every title's vector using cosine similarity and hands you the top matches.

This project uses **all-MiniLM-L6-v2**, a fast and lightweight sentence-transformer model from Hugging Face, to power the whole thing.

---

## Why This Project Matters

Semantic search is one of the foundational building blocks behind:

- **Vector databases** like Pinecone, Weaviate, and Chroma
- **RAG (Retrieval-Augmented Generation)** pipelines used in modern LLM apps
- **Recommendation systems** that go beyond collaborative filtering
- **AI-powered search** in products like Google, Notion, and Spotify

If you're learning NLP, embeddings, or building toward a full RAG pipeline, this is a clean, hands-on starting point.

---

## Features

| Feature | Details |
|---|---|
| Natural-language queries | Search using everyday phrases like *"scary supernatural thriller"* |
| Sentence embeddings | Powered by the `all-MiniLM-L6-v2` transformer model |
| Cosine similarity | Ranks results by how close each title's meaning is to your query |
| Cached embeddings | Embeddings are saved as `.npy` so subsequent runs start instantly |
| Top-5 results | Returns title, type, year, genres, similarity score, and a description snippet |

---

## Project Structure

```
netflix-semantic-search-engine/
│
├── data/
│   └── netflix_titles.csv          # Netflix titles dataset
│
├── src/
│   ├── main.py                     # Entry point — run this
│   ├── embedder.py                 # Model loading & embedding generation
│   ├── search.py                   # Query embedding & cosine search
│   └── utils.py                    # Helpers (validation, text cleaning, printing)
│
├── artifacts/
│   └── embeddings.npy              # Generated locally (gitignored)
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

```bash
# Clone the repo
git clone https://github.com/Girijaesh/netflix-semantic-search-engine.git
cd netflix-semantic-search-engine

# (Optional) Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
python src/main.py
```

The first run downloads the embedding model and generates vectors for all ~8,800 titles (takes a minute or two). After that, cached embeddings make startup nearly instant.

---

## Example Queries

| Query | What It Finds |
|---|---|
| `romantic high school comedy` | Teen rom-coms like *To All the Boys I've Loved Before* |
| `crime thriller based on real events` | True-crime dramas and intense thrillers |
| `emotional family drama` | Heartfelt family stories and relationship dramas |
| `stand-up comedy special` | Stand-up specials from popular comedians |
| `anime adventure with superpowers` | Shonen-style anime action series |

---

## Example Output

```
Enter your search query: romantic high school comedy

Top 5 semantic matches for: "romantic high school comedy"

  1. [Movie] To All the Boys I've Loved Before (2018)  |  score: 0.6523
     Genres : Children & Family Movies, Comedies, Romantic Movies
     Summary: A teenage girl's secret love letters are unexpectedly mailed out...

  2. [Movie] The Kissing Booth (2018)  |  score: 0.6301
     Genres : Comedies, Romantic Movies
     Summary: When a high school student is dared to kiss the hottest guy ...

  ...
```

*(Actual scores may vary slightly depending on model version.)*

---

## How It Works — Under the Hood

1. **Load** the Netflix dataset from `data/netflix_titles.csv`.
2. **Combine** title, type, director, genres, and description into one searchable string per row.
3. **Embed** every row using `all-MiniLM-L6-v2` (384-dimensional vectors).
4. **Cache** the embeddings to `artifacts/embeddings.npy`.
5. **Embed** the user query with the same model.
6. **Rank** all titles by cosine similarity to the query.
7. **Return** the top 5 matches with metadata and scores.

---

## Future Improvements

Here are some natural next steps to level this project up:

- **Add a Streamlit or Gradio UI** for a visual, browser-based search experience
- **Use FAISS or Annoy** for sub-millisecond approximate nearest-neighbor search
- **Support filters** by year, type (Movie / TV Show), rating, or country
- **Extend into a full RAG recommender** by feeding top results into an LLM for conversational recommendations
- **Swap in a larger model** (e.g., `all-mpnet-base-v2`) for even better accuracy
- **Add hybrid search** that combines semantic and keyword matching

---

## Tech Stack

- **Python 3.8+**
- **pandas** — data wrangling
- **NumPy** — numerical computation
- **scikit-learn** — cosine similarity
- **sentence-transformers** — embedding generation (Hugging Face)

---

## License

This project is open source and available under the [MIT License](LICENSE).
