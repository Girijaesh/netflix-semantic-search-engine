"""
Utility helpers for the Netflix Semantic Search Engine.

Handles directory creation, dataset validation, text cleaning,
and formatted console output.
"""

import os
from pathlib import Path


def ensure_directories(*dirs):
    """Create directories if they don't already exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def validate_dataset(filepath):
    """Check that the dataset file exists and is readable."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Make sure netflix_titles.csv is inside the data/ folder."
        )
    if path.stat().st_size == 0:
        raise ValueError(f"Dataset at '{filepath}' is empty.")
    return path


def clean_text(value):
    """
    Return a cleaned string from a potentially missing value.
    NaN / None become empty strings; everything else is stripped.
    """
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def print_banner(title, width=60):
    """Print a nicely formatted banner to the console."""
    border = "=" * width
    padding = (width - len(title)) // 2
    print(f"\n{border}")
    print(f"{' ' * padding}{title}")
    print(f"{border}\n")


def print_result(rank, row, score):
    """
    Pretty-print a single search result with ranking, metadata,
    and a truncated description snippet.
    """
    kind = clean_text(row.get("type", ""))
    title = clean_text(row.get("title", ""))
    year = row.get("release_year", "N/A")
    genres = clean_text(row.get("listed_in", ""))
    desc = clean_text(row.get("description", ""))

    # Keep the snippet short so it doesn't flood the terminal
    snippet = desc[:120] + "..." if len(desc) > 120 else desc

    print(f"  {rank}. [{kind}] {title} ({year})  |  score: {score:.4f}")
    print(f"     Genres : {genres}")
    print(f"     Summary: {snippet}")
    print()
