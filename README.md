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

1. **Faster search doesn't fix it: even exact search loses a third of its quality.** With identical queries and relevant documents, exact (brute-force) dense retrieval falls from 63.6 to 42.6 NDCG@10 (−33%) and BM25 from 50.1 to 31.0 (−38%). Dense recall@100 falls from 87.1 to 70.1, so at 1M almost a third of the relevant documents never reach the reranker. The loss is in what the embeddings rank highest, not in how efficiently they are searched.
2. **The damage varies widely by dataset.** From 10K to 1M, dense NDCG@10 drops 22% on SciFact, 38% on FiQA and 75% on NFCorpus. One hypothesis, not tested here: the closer the distractors are to a domain, the more they hurt. NFCorpus asks consumer nutrition and health questions, a topic web passages cover heavily, while SciFact's specialist vocabulary is rarely matched by web text.
3. **HNSW gives up essentially nothing.** It stays within 0.2 NDCG@10 of exact search at every tier (not significant at 100K or 1M), at 1.2 ms per query against 130 ms at 1M. Exact search time grows linearly (1.0 → 12.3 → 130 ms); HNSW barely moves (0.6 → 0.7 → 1.2 ms). The loss of quality comes from the corpus, not the index.
4. **Reranking's marginal benefit increases with scale.** The cross-encoder adds +2.6, +2.8 and +4.2 NDCG@10 over HNSW at 10K, 100K and 1M, all significant. Relative to first-stage quality the gain more than doubles (+4% → +10%), and the absolute gain grows significantly from 100K to 1M (p < 0.001). It is also ~99% of end-to-end latency: about 1 s per query to score 100 candidates on a T4.
5. **Hybrid fusion did not help on these datasets.** Equal-weight RRF of BM25 and HNSW is significantly worse than HNSW alone at every tier (−2.3 to −3.4). The loss comes from FiQA, where BM25 is weak (−4 to −5); on SciFact and NFCorpus fusion is neutral. After reranking, no statistically significant difference was detected between hybrid and dense candidates at any tier (|Δ| ≤ 0.5, p > 0.08). This holds for equal-weight RRF with a strong dense model on these three datasets; weighted fusion, a weaker embedding model, or keyword-heavy queries (product codes, identifiers) could change it.
6. **Compression saves memory and some time; routing saves neither on one node.** IVF-PQ shrinks the 1M index 25× against IVF-Flat (1.55 GB → 63 MB) and cuts median latency by about 35% (1.1 → 0.7 ms), at a cost of 4.9 NDCG@10. Routing each query to 4 of 16 k-means partitions matches global hybrid search within noise at 100K and 1M, but is 2× slower on one machine because the four searches run in sequence. Its value is splitting an index across machines, not speeding up a single node.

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

<p>
  <img src="results/plots/ndcg_vs_corpus.png" width="49%" alt="NDCG@10 vs corpus size">
  <img src="results/plots/quality_vs_latency.png" width="49%" alt="Quality vs latency at 1M docs">
  <img src="results/plots/latency_vs_corpus.png" width="49%" alt="First-stage latency vs corpus size">
  <img src="results/plots/index_size_vs_corpus.png" width="49%" alt="Index size vs corpus size">
</p>

**By dataset** (NDCG@10, exact dense → HNSW + rerank):

| Dataset | Queries | 10K | 100K | 1M | Dense drop 10K → 1M |
|---|---|---|---|---|---|
| SciFact | 300 | 82.4 → 83.5 | 68.2 → 70.8 | 64.2 → 67.7 | −22% |
| FiQA | 648 | 56.9 → 60.1 | 39.8 → 42.5 | 35.2 → 39.8 | −38% |
| NFCorpus | 50 | 37.4 → 36.8 | 23.3 → 26.4 | 9.2 → 9.6 | −75% |

**Indexes at 1M** (FAISS and BM25 build on the CPU, here the runtime's 2 vCPUs; the T4 runs only the embedding model and the reranker):

| Index | Size | Build |
|---|---|---|
| Exact (float32) | 1.54 GB | – |
| HNSW | 1.81 GB | 20.1 min |
| IVF-Flat | 1.55 GB | 1.7 min |
| IVF-PQ | 63 MB | 2.1 min |
| BM25 | 257 MB | 1.6 min |
| 16 partitions (HNSW + BM25 each) | 2.07 GB | 12.9 min |

**Significance.** Every comparison above is a paired bootstrap over queries (10,000 resamples). Deltas, 95% intervals and p-values are in [`results/tiers/comparisons.md`](results/tiers/comparisons.md). Full metrics for every tier and pipeline (MRR@10, precision@10, p95/p99 latency, per-dataset and per-query scores) and the exact configuration are in [`results/tiers/`](results/tiers/).

**Caveats.**

- **One run, one seed.** All numbers come from a single distractor sample and a single set of index builds (HNSW insertion order, IVF and k-means training) on one Colab runtime: a Tesla T4 for embedding and reranking, 2 vCPUs for index builds and search, 13 GB RAM. The confidence intervals cover query sampling, not seed variance. Relative comparisons are meaningful; absolute latencies are not production figures.
- **Unlabeled relevant distractors.** Some web passages may answer a query without being labeled relevant, so retrieving them counts as a miss. Incomplete relevance judgments may therefore exaggerate the measured decline.
- **Index quality is measured against relevance labels**, not as ANN recall against exact search's top-k. HNSW's per-query scores match exact search closely, but the overlap of the two result lists was not measured directly.
- **Small subsets.** NFCorpus has only 50 queries, so its per-dataset numbers are noisy.
- **Rerank cost.** It falls at larger tiers (1.46 s → 0.98 s), most likely because more of the candidates are short MS MARCO passages.

## Conclusion

Growing the corpus 100× with the queries and answers unchanged cost a third of retrieval quality, and making search faster does not fix it: exact search degrades just as much as HNSW. Nearly all of the loss is decided in the first stage, before any reranking. At 1M documents, 30% of the relevant documents are not among dense retrieval's top 100, and nothing downstream can recover them. How badly quality degrades varies widely by domain, possibly with how much the surrounding noise resembles it.

What held up and what didn't:

- **Approximate search is not the bottleneck.** HNSW matched exact search at every tier at a hundredth of the latency. When quality drops at scale, the cause is the larger corpus, not the index.
- **Reranking is the best use of extra latency, and its marginal benefit increases with scale.** It was the only stage that recovered quality, and its relative gain grew from 4% to 10%. It also accounts for nearly all the latency.
- **Equal-weight hybrid fusion is not a safe default.** On these datasets it never improved on a strong dense model, and it hurt where BM25 was weak. Whether fusion helps depends on the data and the retrievers, so it should be measured, not assumed.
- **IVF-PQ and partition routing are resource trade-offs.** PQ makes the index 25× smaller and about 35% faster than IVF-Flat, at a measurable cost in quality. Routing matched global search but was slower on a single node; its value is spreading an index across machines.

**In practice:** evaluate at the corpus size you will actually run, because results at 10K did not predict results at 1M. Use HNSW. Measure recall@100 of the first stage, since it caps every later stage. Spend the latency budget on reranking before adding fusion.

**Next:** repeat the runs across several seeds (distractor samples and index builds) to measure seed variance; report ANN recall@k against exact search's top-k; weighted or learned fusion instead of equal-weight RRF; reranking fewer candidates (top-20 or top-50) to cut the ~1 s cost; and near-duplicate distractors from the same domains, which should be harder than web passages.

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
- **Latency.** Query embedding and reranking do not depend on corpus size (the reranker always scores 100 candidates), so they are timed separately on 50 queries per tier, uncached. Reranker scores are otherwise served from a cache shared across tiers. The measured rerank cost still varies by tier (1.46 s at 10K, 0.98 s at 1M), most likely because candidate length changes as short web passages enter the shortlist.
- **Configuration.** All parameters live in [`configs/default.yaml`](configs/default.yaml): HNSW M=32/efC=200/efSearch=128; IVF nlist=4√N capped at 1 centroid per 39 training points, nprobe=16; BM25 k1=0.9, b=0.4; RRF k=60.

## Validation

Before any scaling, the retrievers were checked on FiQA alone (57K docs, all 648 test queries) against published scores: BM25 scored 23.3 NDCG@10 (published 23.6, BEIR) and dense retrieval 40.4 (published 40.3, model card) ([`results/validation_fiqa.json`](results/validation_fiqa.json)). The metric code matches the standard trec_eval definitions, and every result file is checked for internal consistency (per-query scores average to the reported metrics, and reranking leaves recall@100 unchanged).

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

With embeddings in place, the experiment runs anywhere. The analysis needs only the result files:

```bash
python -m needlestack.experiments.run_tiers       # every pipeline at every tier -> results/tiers/
python -m needlestack.experiments.significance    # paired bootstrap -> results/tiers/comparisons.md
python -m needlestack.experiments.plots           # -> results/plots/
```

## Layout

```
needlestack/
  data/          BEIR + MS MARCO loading, seeded master ordering, tiers
  embed/         resumable, fingerprinted sharded embedding (CPU / CUDA / TPU)
  index/         exact, HNSW, IVF, IVF-PQ, BM25, k-means partitions
  pipelines/     bm25, dense, hybrid, partitioned, rerank
  rerank/        cross-encoder with an on-disk score cache
  eval/          NDCG / recall / MRR and the latency harness
  experiments/   tier runner, integrity checks, summary, significance tests, plots
configs/       one YAML file drives every experiment
notebooks/     Colab runbooks for the accelerator-bound steps
results/       measured results (JSON) and plots
tests/
```

## License

MIT
