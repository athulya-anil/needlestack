# Needlestack

**Finding the needle as the haystack grows.** A benchmark of how retrieval pipelines hold up as a corpus grows from 10K to 1M documents: what happens to quality, latency and memory for keyword search, dense search, approximate nearest neighbors, hybrid fusion, partition routing and cross-encoder reranking when the relevant documents stay fixed and the noise around them grows 100x.

```mermaid
graph LR
    Q[Query] --> P[Partition<br/>routing]
    P --> ANN[Dense ANN<br/>HNSW / IVF-PQ]
    Q --> BM25[BM25]
    ANN --> RRF[RRF fusion]
    BM25 --> RRF
    RRF --> C[Top-100<br/>candidates]
    C --> RR[Cross-encoder<br/>rerank]
    RR --> TOP[Top-10]
```

Every stage is swappable and measured on its own, so each one has to earn its place at each corpus size.

## Status

| Phase | | |
|---|---|---|
| 1. Baseline pipeline on FiQA (57K docs) | ✅ done | [results](#baseline-results) |
| 2. Embed the 1M-doc corpus | ✅ done | 52 min on a T4 (322 docs/s), [`embed_master_colab.ipynb`](notebooks/embed_master_colab.ipynb) |
| 3. Scaling experiments at 10K / 100K / 1M | 🔄 in progress | [`run_tiers_colab.ipynb`](notebooks/run_tiers_colab.ipynb) |
| 4. Results write-up and plots | ⏳ | |

## Baseline results

NDCG@10 ×100 on all 648 FiQA test queries ([`results/baseline_fiqa_all.json`](results/baseline_fiqa_all.json)):

| Method | NDCG@10 | Published |
|---|---|---|
| BM25 | 23.3 | 23.6 (BEIR) |
| Dense (bge-small-en-v1.5) | 40.4 | 40.3 (model card) |
| Hybrid (RRF, k=60) | 35.0 | |
| Hybrid + rerank (bge-reranker-v2-m3) | **43.3** | |

BM25 and dense reproduce their published scores, so the pipeline is wired correctly. The interesting result: **equal-weight fusion is worse than dense alone** (35.0 vs 40.4). BM25 is much weaker on this corpus, and RRF gives its misses seats in the top-10. Reranking recovers and wins overall. Whether fusion helps or hurts as distractors pile up is one of the questions the scaling runs answer. Step-by-step code in [`baseline/`](baseline/README.md).

## The benchmark corpus

Labeled documents from three [BEIR](https://github.com/beir-cellar/beir) datasets are the needles; [MS MARCO](https://microsoft.github.io/msmarco/) web passages are the haystack. Each tier is a prefix of one seeded ordering, so larger tiers contain every smaller one and the 998 evaluation queries are identical across tiers.

| Tier | Labeled docs (FiQA, SciFact, NFCorpus) | MS MARCO distractors | Eval queries |
|---|---|---|---|
| 10K | 10,000 | 0 | 998 |
| 100K | 66,454 | 33,546 | 998 |
| 1M | 66,454 | 933,546 | 998 |

All 3,401 relevant documents are in every tier, so any drop in quality from 10K to 1M comes from the added noise, not from missing answers.

## Layout

```
needlestack/   the package
  data/          BEIR + MS MARCO loading, seeded master ordering, tiers
  embed/         resumable sharded embedding (CPU / CUDA / TPU)
  index/         exact, HNSW, IVF-PQ, BM25, k-means partitions
  pipelines/     bm25, dense, hybrid, partitioned, rerank
  rerank/        cross-encoder with an on-disk score cache
  eval/          NDCG / recall metrics and latency harness
  experiments/   the tier runner: every pipeline at every corpus size
baseline/      step-by-step hybrid retrieval on FiQA (the reference pipeline)
configs/       one YAML config drives everything
notebooks/     Colab notebooks for the GPU/TPU-heavy steps
results/       measured numbers (JSON)
tests/
```

## Setup

```bash
git clone https://github.com/athulya-anil/needlestack.git && cd needlestack
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

On Intel Macs, torch 2.2.2 is the last available wheel: install with `pip install -c constraints-intel-mac.txt -e ".[dev]"`.

Embedding and reranking are slow on a laptop CPU (~7 docs/s), so those steps run on Colab and the results are copied back:

| Notebook | What it does | Runtime | Open |
|---|---|---|---|
| `embed_fiqa_tpu.ipynb` | Embed FiQA (57K docs) | TPU, ~2 min | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/embed_fiqa_tpu.ipynb) |
| `eval_fiqa_colab.ipynb` | Evaluate the FiQA baseline | GPU, 5–30 min | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/eval_fiqa_colab.ipynb) |
| `embed_master_colab.ipynb` | Embed the 1M-doc benchmark corpus | GPU or TPU, ~1 h on a T4 | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/embed_master_colab.ipynb) |
| `run_tiers_colab.ipynb` | Run every pipeline at 10K / 100K / 1M | GPU, ~1.5–3 h | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/run_tiers_colab.ipynb) |

The TPU encoder pads to fixed length buckets so XLA compiles four graphs instead of one per batch; its output matches the CPU encoder to cosine 0.99999.

## License

MIT
