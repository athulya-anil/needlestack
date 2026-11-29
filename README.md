# Needlestack

Finding the needle as the haystack grows: a benchmark of retrieval pipelines from 10K to 1M+ documents.

Pipeline: partition routing -> ANN (dense) + BM25 (lexical) -> RRF fusion -> top-100 candidates -> cross-encoder rerank -> top-10.

Work in progress. Results, plots and analysis land here once the experiments run.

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
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# Intel Macs: torch 2.2.2 is the last wheel, pin the matching stack
pip install -c constraints-intel-mac.txt -e ".[dev]"
pytest
```

Embedding is the slow part on CPU (~7 docs/s for FiQA on an i5-8257U), so
`notebooks/embed_colab.ipynb` embeds on a free GPU and the shards are copied back.
