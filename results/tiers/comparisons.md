| Docs | Comparison | Δ NDCG@10 | 95% CI | p |
|---|---|---|---|---|
| 10,000 | ann_hnsw vs exact_dense | -0.2 | [-0.5, -0.0] | 0.037 |
| 10,000 | ann_ivf vs exact_dense | -1.8 | [-2.6, -1.1] | 0.000 |
| 10,000 | ann_ivfpq vs ann_ivf | -4.4 | [-5.4, -3.5] | 0.000 |
| 10,000 | hybrid vs ann_hnsw | -3.4 | [-4.9, -1.9] | 0.000 |
| 10,000 | dense_rerank vs ann_hnsw | +2.6 | [+1.1, +4.1] | 0.000 |
| 10,000 | hybrid_rerank vs dense_rerank | -0.5 | [-1.0, +0.1] | 0.088 |
| 10,000 | partitioned vs hybrid | -1.3 | [-2.2, -0.4] | 0.005 |
| 100,000 | ann_hnsw vs exact_dense | -0.1 | [-0.4, +0.2] | 0.550 |
| 100,000 | ann_ivf vs exact_dense | -2.9 | [-3.9, -2.0] | 0.000 |
| 100,000 | ann_ivfpq vs ann_ivf | -5.3 | [-6.4, -4.3] | 0.000 |
| 100,000 | hybrid vs ann_hnsw | -2.3 | [-3.7, -1.0] | 0.000 |
| 100,000 | dense_rerank vs ann_hnsw | +2.8 | [+1.4, +4.2] | 0.000 |
| 100,000 | hybrid_rerank vs dense_rerank | +0.4 | [-0.3, +1.2] | 0.293 |
| 100,000 | partitioned vs hybrid | -0.5 | [-1.5, +0.4] | 0.253 |
| 1,000,000 | ann_hnsw vs exact_dense | -0.1 | [-0.3, +0.0] | 0.315 |
| 1,000,000 | ann_ivf vs exact_dense | -2.3 | [-3.2, -1.4] | 0.000 |
| 1,000,000 | ann_ivfpq vs ann_ivf | -4.9 | [-6.0, -3.8] | 0.000 |
| 1,000,000 | hybrid vs ann_hnsw | -2.5 | [-3.8, -1.1] | 0.000 |
| 1,000,000 | dense_rerank vs ann_hnsw | +4.2 | [+2.8, +5.6] | 0.000 |
| 1,000,000 | hybrid_rerank vs dense_rerank | +0.1 | [-0.5, +0.7] | 0.831 |
| 1,000,000 | partitioned vs hybrid | -0.3 | [-1.2, +0.6] | 0.499 |
