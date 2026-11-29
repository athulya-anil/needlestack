# Needlestack

Finding the needle as the haystack grows: a benchmark of retrieval pipelines from 10K to 1M+ documents.

Pipeline: partition routing -> ANN (dense) + BM25 (lexical) -> RRF fusion -> top-100 candidates -> cross-encoder rerank -> top-10.

Work in progress. The scaling results (10K → 1M) land here once the experiments run.

**Baseline (FiQA, 57K docs, 648 test queries), NDCG@10 ×100:** BM25 23.3 · dense 40.4 · hybrid (RRF) 35.0 · hybrid + rerank **43.3**. Details in [`baseline/`](baseline/README.md).

## Layout

```
baseline/      step-by-step hybrid retrieval on FiQA, the reference pipeline
needlestack/   the package: data, embed, index, pipelines, rerank, eval, api
configs/       one YAML config drives everything
notebooks/     GPU embedding notebook (Colab/Kaggle)
tests/
```

## Setup

```bash
git clone https://github.com/athulya-anil/needlestack.git && cd needlestack
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# Intel Macs: torch 2.2.2 is the last wheel, pin the matching stack
pip install -c constraints-intel-mac.txt -e ".[dev]"
pytest
```

Embedding is the slow part on CPU (~7 docs/s for FiQA on an i5-8257U), so it runs
on Colab and the shards are copied back:

| Notebook | What it does | Open |
|---|---|---|
| `notebooks/embed_fiqa_tpu.ipynb` | FiQA baseline corpus (57K docs), TPU | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/embed_fiqa_tpu.ipynb) |
| `notebooks/eval_fiqa_colab.ipynb` | Evaluates the FiQA baseline (BM25, dense, hybrid, rerank), GPU | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/eval_fiqa_colab.ipynb) |
| `notebooks/embed_master_tpu.ipynb` | First 1M docs of the master corpus, TPU | [Open in Colab](https://colab.research.google.com/github/athulya-anil/needlestack/blob/main/notebooks/embed_master_tpu.ipynb) |
