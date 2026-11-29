# Baseline: hybrid retrieval on FiQA

The reference pipeline the rest of Needlestack is measured against, built step by step on one fixed corpus before any scaling work: **BM25 + dense embeddings, fused with Reciprocal Rank Fusion, then reranked by a cross-encoder.** Everything runs locally with open models. No API keys.

The corpus is [FiQA-2018](https://sites.google.com/view/fiqa): 57,638 financial forum posts and 648 labeled test questions. It has human relevance judgments, so every stage gets a real NDCG@10 instead of eyeballed examples.

![How a BEIR dataset is structured](./assets/beir-dataset.png)

## The stack

```mermaid
graph LR
    Q[Query] --> BM25[BM25<br/>bm25s]
    Q --> DENSE[Dense<br/>bge-small-en-v1.5]
    BM25 --> RRF[Reciprocal<br/>Rank Fusion]
    DENSE --> RRF
    RRF --> RR[Cross-encoder<br/>bge-reranker-v2-m3]
    RR --> TOP[Top-10]
```

1. **BM25** scores keyword overlap with IDF weighting. Strong on exact terms (tickers, form codes like `1099-MISC`), blind to paraphrase.
2. **Dense** (`BAAI/bge-small-en-v1.5`, 384-d) embeds queries and docs separately. Strong on paraphrase ("rainy-day fund" vs "emergency savings"), weak on rare exact terms.
3. **RRF** combines the two rankings by rank, not score, so BM25's unbounded scores and cosine similarities never have to be calibrated against each other.
4. **Reranker** (`BAAI/bge-reranker-v2-m3`) reads query and document together and rescores the top-50 fused candidates. Slow per pair, so it only sees the shortlist.

## Files

| Step | File | What it does |
|---|---|---|
| 0 | [`0-download-data.py`](./0-download-data.py) | Fetch FiQA from the Hugging Face BeIR repos into `data/fiqa/` as parquet |
| 1 | [`1-explore-data.py`](./1-explore-data.py) | Look at a document, a query and a relevance judgment |
| 2 | [`2-bm25.py`](./2-bm25.py) | Build, save and query a BM25 index |
| 3 | [`3-embed.py`](./3-embed.py) | Embed the corpus into resumable shards, search by cosine |
| 4 | [`4-rrf.py`](./4-rrf.py) | Fuse BM25 and dense rankings |
| 5 | [`5-rerank.py`](./5-rerank.py) | Rerank the top-50 hybrid candidates |
| 6 | [`6-evaluate.py`](./6-evaluate.py) | NDCG@10 for all four stages |

[`utils/`](./utils/) holds the reusable versions (`retrievers.py`, `fusion.py`, `reranker.py`) that steps 4–6 import, so each numbered file only builds the one new idea. [`docs/`](./docs/) has a short explainer per concept.

## Run it

```bash
# from the repo root, after `pip install -e ".[dev]"`
python baseline/0-download-data.py
python baseline/1-explore-data.py
python baseline/2-bm25.py
python baseline/3-embed.py            # slow on CPU; or embed on a TPU/GPU with notebooks/embed_fiqa_tpu.ipynb
python baseline/4-rrf.py
python baseline/5-rerank.py
python baseline/6-evaluate.py         # 50 sampled test queries (seed 42)
python baseline/6-evaluate.py --all   # all 648 test queries
```

Models download from Hugging Face on first use. `3-embed.py` writes shards to `indexes/dense/` and skips any shard already there, so shards copied back from the Colab notebook are reused as-is.

## Results

NDCG@10 on all 648 FiQA test queries (`python baseline/6-evaluate.py --all`, [`results/baseline_fiqa_all.json`](../results/baseline_fiqa_all.json)):

| Method | NDCG@10 ×100 |
|---|---|
| BM25 | 23.3 |
| Dense (bge-small-en-v1.5) | 40.4 |
| Hybrid (RRF, k=60) | 35.0 |
| Hybrid + rerank (bge-reranker-v2-m3, top-50) | **43.3** |

BM25 and dense match their published FiQA scores (23.6 and 40.3). Equal-weight RRF lands below dense alone because BM25 is much weaker on this corpus; the reranker recovers and wins overall. Embedding the corpus took 107 s on a Colab TPU v5e-1 (540 docs/s); the full eval took 33 min on a T4, nearly all of it the reranker.

## Design choices

- **`bm25s`** for BM25: sparse-matrix scoring that is far faster than `rank_bm25`, with clean save/load ([bm25s](https://github.com/xhluca/bm25s)).
- **bge-small for dense**: small enough to embed 1M docs on a free GPU, and the instruction-prefixed queries it expects are handled in the encoder.
- **RRF with k=60**: the value from the original paper and still the standard default ([Cormack et al., SIGIR 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)).
- **bge-reranker-v2-m3**: strongest open-weight cross-encoder that still runs on CPU at this scale ([model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)).
- **numpy, no vector DB**: at 57K docs a single matrix product is faster than any index. The ANN indexes in `needlestack/index/` take over once the corpus grows.
