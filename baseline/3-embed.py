"""
Dense retrieval. Embed every document once with BAAI/bge-small-en-v1.5,
cache the matrix as numpy shards, then answer queries by cosine similarity.

Dense embeddings catch paraphrase. A query that says 'park my emergency fund'
matches a document that says 'safe place for short-term savings', even though
no word overlaps. They lose on exact symbols and rare terms (the BM25 win
condition: ticker symbols, tax form codes, regulation names).

The model runs locally (GPU if present), and the embeddings are written in
resumable shards, so a killed run picks up where it stopped. bge v1.5 wants an
instruction prefix on queries but not on documents.

More info: https://huggingface.co/BAAI/bge-small-en-v1.5
"""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
from needlestack.embed.sharded import embed_corpus
from utils.retrievers import CFG, get_encoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # per-request download logs

DATA_DIR = Path(__file__).parent / "data" / "fiqa"
INDEX_DIR = Path(__file__).parent / "indexes" / "dense"


# --------------------------------------------------------------
# Step 1: Embed the corpus in resumable shards
# --------------------------------------------------------------

corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
doc_ids = corpus["_id"].tolist()
encoder = get_encoder()

# ~38 FiQA docs have blank text; embed_corpus swaps in a placeholder so the
# row order stays aligned with the BM25 index.
doc_embeddings = embed_corpus(doc_ids, corpus["text"].tolist(), INDEX_DIR, encoder, CFG.embedding)


# --------------------------------------------------------------
# Step 2: Query by cosine similarity
# --------------------------------------------------------------

# Vectors come back L2-normalized, so cosine is a single dot product.


def search_dense(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the top-k (doc_id, similarity) pairs for a query."""
    query_vec = encoder.encode_queries([query])[0]
    scores = doc_embeddings @ query_vec
    top_k = np.argsort(-scores)[:k]
    return [(doc_ids[i], float(scores[i])) for i in top_k]


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nQuery: {query}\n")
    for i, (doc_id, score) in enumerate(search_dense(query, k=5), 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"{i}. [{score:.3f}] {doc_id} {text}\n")
