# Needlestack

**Finding the needle as the haystack grows.** A controlled benchmark of how retrieval pipelines behave as a corpus grows from 10K to 1M documents. Keyword search, exact and approximate dense search, hybrid fusion, partition routing and cross-encoder reranking are each measured for quality, latency and index size. The queries and their relevant documents stay fixed while the irrelevant documents around them grow 100×.

```mermaid
graph LR
    Q[Query] --> P[Partition<br/>routing]
    P --> ANN[Dense ANN<br/>HNSW / IVF / IVF-PQ]
    Q --> BM25[BM25]
    ANN --> RRF[RRF fusion]
    BM25 --> RRF
    RRF --> C[Top-100<br/>candidates]
    C --> RR[Cross-encoder<br/>rerank]
    RR --> TOP[Top-10]
```

Every stage can be swapped out and is measured on its own, so each one has to justify its cost at each corpus size.

## Key findings

1. **100× more documents costs a third of the quality.** With identical queries and relevant documents, exact dense retrieval falls from 63.6 to 42.6 NDCG@10 (−33%) and BM25 from 50.1 to 31.0 (−38%). Recall@100 for dense retrieval falls from 87.1 to 70.1, so at 1M almost a third of the relevant documents never reach the reranker.
2. **HNSW gives up essentially nothing.** It stays within 0.1 NDCG@10 of exact search at every tier, while its median latency at 1M is 1.2 ms against 130 ms. Exact search time grows linearly with the corpus (1.0 → 12.3 → 130 ms); HNSW grows slowly (0.6 → 0.7 → 1.2 ms).
3. **Reranking matters more as the corpus grows.** The cross-encoder adds +2.6, +2.8 and +4.2 NDCG@10 over HNSW at 10K, 100K and 1M (+4%, +6%, +10% relative). It is also ~99% of end-to-end latency: about 1 s per query to score 100 candidates on a T4.
4. **Hybrid fusion did not help at any scale.** Equal-weight RRF of BM25 and dense scores 2.4–3.6 points below dense alone at every tier. After reranking it ties dense (46.7 vs 46.7 at 1M). BM25's extra candidates add as many misses as hits to the shortlist.
5. **Compression and routing trade quality for resources, not speed.** IVF-PQ costs ~5 points over IVF-Flat. k-means partition routing (4 of 16 partitions) is slightly worse than global hybrid search and 2× slower on one machine, since it runs four searches in sequence. Its use is splitting an index across machines so no node holds the whole corpus, not speeding up a single node.

## Results

NDCG@10 ×100 on 998 queries (FiQA 648, SciFact 300, NFCorpus 50). Latency is the median per query: single-threaded FAISS search on 2 vCPUs, and the cross-encoder (fp16) on one T4. For reranked pipelines it is first-stage latency plus an uncached rerank of the 100 candidates.

| Pipeline | 10K | 100K | 1M | Recall@100 at 1M | p50 at 1M |
|---|---|---|---|---|---|
| BM25 | 50.1 | 35.5 | 31.0 | 55.1 | 4.1 ms |
| Exact dense | 63.6 | 47.5 | 42.6 | 70.1 | 130.4 ms |
| HNSW (M=32, efSearch=128) | 63.4 | 47.4 | 42.5 | 70.0 | 1.2 ms |
| IVF-Flat (nprobe=16) | 61.7 | 44.6 | 40.3 | 63.9 | 1.1 ms |
| IVF-PQ (48×8 bit) | 57.3 | 39.3 | 35.4 | 60.7 | 0.7 ms |
| Hybrid (HNSW + BM25, RRF) | 60.0 | 45.1 | 40.0 | 69.7 | 5.4 ms |
| Partitioned (4 of 16, hybrid) | 58.7 | 44.6 | 39.7 | 66.8 | 11.4 ms |
| HNSW + rerank | **66.0** | 50.2 | **46.7** | 70.0 | 980 ms |
| Hybrid + rerank | 65.5 | **50.6** | **46.7** | 69.7 | 984 ms |
| Partitioned + rerank | 64.0 | 49.1 | 45.2 | 66.8 | 990 ms |

Full metrics for every tier and pipeline (including MRR@10 and p95 latency), index build times and sizes, and the exact configuration are in [`results/tiers/`](results/tiers/). The rerank cost per query falls at larger tiers (1.46 s → 0.98 s), most likely because more of the candidates are short MS MARCO passages.

**Caveats.** All numbers come from one run on one Colab runtime (Tesla T4, 2 vCPUs, 13 GB RAM). Relative comparisons are meaningful; absolute latencies are not production figures. Differences under ~0.5 NDCG@10 (such as hybrid vs dense after reranking) are within noise. The distractors are general web passages, so they test robustness to off-topic noise more than to near-duplicate confusers.

## How the benchmark is built

Labeled documents from three [BEIR](https://github.com/beir-cellar/beir) datasets are the needles, and [MS MARCO](https://microsoft.github.io/msmarco/) passages are the haystack. One seeded ordering of 1,066,454 documents defines every tier as a prefix. Larger tiers therefore contain every smaller one, and the 998 evaluation queries are identical across tiers.

| Tier | Labeled docs (FiQA, SciFact, NFCorpus) | MS MARCO distractors | Eval queries |
|---|---|---|---|
| 10K | 10,000 | 0 | 998 |
| 100K | 66,454 | 33,546 | 998 |
| 1M | 66,454 | 933,546 | 998 |

All 3,401 relevant documents are in every tier, so any drop in quality comes from the added noise, not from missing answers.

**Method.**

- **Embeddings.** Documents are embedded once with `BAAI/bge-small-en-v1.5` (384-d), in 123 shards on a T4 at 322 docs/s.
- **Integrity checks.** Each shard stores a fingerprint of its document IDs. Before any experiment, the runner verifies every shard against the document order and re-embeds a random sample; minimum cosine to the stored vectors is 0.9999998.
- **Fair comparison.** Every pipeline returns 100 candidates per query, so NDCG@10 and recall@100 come from the same ranking.
- **Latency.** Query embedding and reranking cost the same at every tier, so they are timed separately (uncached), and reranker scores are otherwise served from a cache shared across tiers.
- **Configuration.** All parameters live in [`configs/default.yaml`](configs/default.yaml): HNSW M=32/efC=200/efSearch=128; IVF nlist=4√N capped at 1 centroid per 39 training points, nprobe=16; BM25 k1=0.9, b=0.4; RRF k=60.

## Baseline

The pipeline was first built and validated on FiQA alone (57K docs, 648 test queries). There, BM25 (23.3) and dense (40.4) reproduce their published scores (23.6, 40.3), and hybrid + rerank reaches 43.3. Step-by-step code and explainers are in [`baseline/`](baseline/README.md); results are in [`results/baseline_fiqa_all.json`](results/baseline_fiqa_all.json).

## Reproducing

```bash
git clone https://github.com/athulya-anil/needlestack.git && cd needlestack
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

On Intel Macs, torch 2.2.2 is the last available wheel: `pip install -c constraints-intel-mac.txt -e ".[dev]"`.

Embedding and reranking need an accelerator, so the full runs use Colab with intermediate state kept on Google Drive. Both notebooks are resumable.

| Notebook | Step | Runtime |
|---|---|---|
| [`embed_master_colab.ipynb`](notebooks/embed_master_colab.ipynb) | Build the corpus ordering and embed 1M documents | T4 GPU (or TPU), ~1 h |
| [`run_tiers_colab.ipynb`](notebooks/run_tiers_colab.ipynb) | Every pipeline at 10K / 100K / 1M | T4 GPU, ~3–4 h |

With embeddings in place, the same experiment runs anywhere with `python -m needlestack.experiments.run_tiers`. Plots are generated from the results with `python -m needlestack.experiments.plots`.

## Layout

```
needlestack/
  data/          BEIR + MS MARCO loading, seeded master ordering, tiers
  embed/         resumable, fingerprinted sharded embedding (CPU / CUDA / TPU)
  index/         exact, HNSW, IVF, IVF-PQ, BM25, k-means partitions
  pipelines/     bm25, dense, hybrid, partitioned, rerank
  rerank/        cross-encoder with an on-disk score cache
  eval/          NDCG / recall / MRR and the latency harness
  experiments/   tier runner, integrity checks, summary table, plots
baseline/      step-by-step hybrid retrieval on FiQA
configs/       one YAML file drives every experiment
notebooks/     Colab runbooks for the accelerator-bound steps
results/       measured results (JSON) and plots
tests/
```

## License

MIT
