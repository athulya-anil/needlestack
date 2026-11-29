# How dense retrieval works (and how we do similarity search in numpy)

Dense retrieval is the half of the hybrid stack that BM25 can't do: matching meaning when the words don't overlap. "Park my emergency fund" should rank a document that says "safe place for short-term savings" near the top, even though zero query words appear in it. This doc is the minimum mental model you need to read [`3-embed.py`](../3-embed.py).

## The intuition in one sentence

> An embedding turns a piece of text into a vector. Texts that mean similar things point in similar directions. Retrieval is just finding the document vectors whose direction is closest to the query vector's.

That's it. Everything below is just making that sentence precise.

## The formula

![How dense retrieval ranks documents](../assets/embeddings.png)

Given a query vector $\mathbf{q}$ and a document vector $\mathbf{d}$ (both produced by the same embedding model), we rank by **cosine similarity**:

$$
\text{cos}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \cdot \|\mathbf{d}\|}
$$

It's exactly the cosine of the angle between the two vectors in their high-dimensional space:

- $\cos = 1$ means the vectors point in the same direction (most similar).
- $\cos = 0$ means they're perpendicular (unrelated).
- $\cos = -1$ means they point in opposite directions (opposite meaning, rare in practice with modern embedding models).

| Symbol                  | What it means                                                |
| ----------------------- | ------------------------------------------------------------ |
| $\mathbf{q}, \mathbf{d}$ | The query and document embedding vectors (384-d for `bge-small-en-v1.5`). |
| $\mathbf{q} \cdot \mathbf{d}$ | Dot product: $\sum_i q_i \cdot d_i$. Cheap to compute. |
| $\|\mathbf{q}\|$        | The vector's length (L2 norm): $\sqrt{\sum_i q_i^2}$.       |

## The unit-vector trick

If every vector is **pre-normalized to length 1** (i.e. $\|\mathbf{v}\| = 1$), the denominator becomes $1$ and cosine similarity collapses to a plain dot product:

$$
\text{cos}(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d} \quad \text{(when both vectors are unit length)}
$$

That's why [`3-embed.py`](../3-embed.py) normalizes the corpus matrix once at index time:

```python
doc_embeddings_normed = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
```

And every query at query time:

```python
query_vec /= np.linalg.norm(query_vec)
```

Once both are unit vectors, scoring the entire corpus is a **single matrix-vector product**:

```python
scores = doc_embeddings_normed @ query_vec   # shape: (N,)
```

That's it. No special library, no vector database. For small corpora (under a few million docs), numpy is faster than going through any vector DB because there's no network hop and no index overhead. You only need a vector DB when the matrix no longer fits in RAM or you need filtered/hybrid queries handled by the engine.

## What `3-embed.py` is actually doing

Three phases.

### Phase 1: embed the corpus once, in shards

```python
encoder = get_encoder()  # BAAI/bge-small-en-v1.5 via sentence-transformers
doc_embeddings = embed_corpus(doc_ids, corpus["text"].tolist(), INDEX_DIR, encoder, CFG.embedding)
```

`embed_corpus` splits the corpus into shards of 8,192 docs, encodes each one into 384-d float32 vectors, and saves it as `shard_NNNNN.npy` next to a manifest that fingerprints the doc ids in every shard. A killed run resumes at the first missing shard, and shards made on another machine (the Colab notebook) are picked up as long as the ids match.

This is the slow step: a few docs per second on a laptop CPU, thousands per second on a GPU or TPU. You pay it once. After that, every query costs one small encoder call and one matrix product.

### Phase 2: normalize so cosine = dot product

The encoder is called with `normalize_embeddings=True`, so every doc vector comes back with length 1 and lies on the unit hypersphere. Relative directions are unchanged, but scoring becomes one dot product instead of a dot product plus two norms and a division.

### Phase 3: query

```python
query_vec = encoder.encode_queries([query])[0]   # adds bge's query instruction prefix
scores = doc_embeddings @ query_vec
top_k = np.argsort(-scores)[:k]
```

Embed the query, dot-product it against the whole corpus matrix, sort by descending score, take the top-k. The matrix-vector product is the only meaningful work, and numpy's BLAS backend runs it across all CPU cores.

## When dense is great, when it isn't

**Great at:** paraphrase, intent matching, multilingual when the model is multilingual, anything where the query and the document use *different words to say the same thing*. This is precisely BM25's weakness.

**Bad at:** exact terms, rare identifiers, ticker symbols, regulation names, error codes, function names. The embedding will quietly drift toward "general semantic neighborhood" and rank a doc that talks about *similar* things above the one that contains the exact term you typed. This is precisely BM25's strength. Which is why we fuse the two with RRF in [`4-rrf.py`](../4-rrf.py).

## Other distance metrics you'll see

| Metric              | Formula                                       | When to use                                                    |
| ------------------- | --------------------------------------------- | -------------------------------------------------------------- |
| Cosine similarity   | $\mathbf{q} \cdot \mathbf{d} / (\|\mathbf{q}\| \|\mathbf{d}\|)$ | Default for most text embedding models, including bge.       |
| Dot product (raw)   | $\mathbf{q} \cdot \mathbf{d}$                 | Same as cosine **only if both vectors are unit length**.       |
| Euclidean distance  | $\|\mathbf{q} - \mathbf{d}\|_2$               | Rare in retrieval. Sensitive to magnitude, not just direction. |

The encoder normalizes every vector before it is saved, so the stored matrix and the query vectors are always unit length and a raw dot product is exact cosine. Swapping in a model that doesn't normalize on its own needs no other change.

## Further reading

- bge-small-en-v1.5 model card: [huggingface.co/BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- Reimers & Gurevych, *Sentence-BERT* (2019). The paper that popularized using transformer encoders for retrieval: [arxiv.org/abs/1908.10084](https://arxiv.org/abs/1908.10084)
- MTEB benchmark, for picking an embedding model: [huggingface.co/spaces/mteb/leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
