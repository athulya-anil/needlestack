"""Every pipeline on a tiny corpus with a deterministic fake encoder: shared interface,
sane stage stats, and the obvious doc comes back first."""

import hashlib

import numpy as np
import pytest

from needlestack.config import HNSWConfig, IVFConfig
from needlestack.index.ann import build_hnsw
from needlestack.index.bm25 import BM25Index
from needlestack.index.partitions import domain_partitions, kmeans_partitions
from needlestack.pipelines import ann_hnsw, ann_ivf, exact_dense
from needlestack.pipelines.base import DocStore, Query, SearchResult
from needlestack.pipelines.bm25 import BM25Pipeline
from needlestack.pipelines.full import RerankPipeline
from needlestack.pipelines.hybrid import HybridPipeline
from needlestack.pipelines.partitioned import PartitionedPipeline, build_shards

DIM = 32
TOPICS = {
    "finance": ["roth ira contribution", "index fund expense ratio", "emergency savings account", "mortgage refinance rate"],
    "science": ["protein folding structure", "vaccine immune response", "gene expression cells", "climate carbon dioxide"],
    "misc": ["cat food brands", "football world cup", "pasta recipe tomato", "guitar chords beginner"],
}


class HashEncoder:
    """Bag-of-words hashed into DIM buckets, so word overlap means cosine similarity."""

    def _vec(self, text):
        v = np.zeros(DIM, np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_docs(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_queries(self, texts):
        return self.encode_docs(texts)


class OverlapReranker:
    name = "overlap"

    def score(self, query, doc_ids, doc_texts):
        q = set(query.split())
        return np.array([len(q & set(t.split())) for t in doc_texts], np.float32)


@pytest.fixture(scope="module")
def world():
    texts, domains = [], []
    for domain, phrases in TOPICS.items():
        for i in range(60):
            texts.append(f"{phrases[i % 4]} note {domain} {i}")
            domains.append(domain)
    docs = DocStore(np.array([f"d{i}" for i in range(len(texts))]), texts, np.array(domains))
    enc = HashEncoder()
    vecs = enc.encode_docs(texts)
    bm25 = BM25Index.build(texts, k1=0.9, b=0.4, method="lucene", stemmer="english")
    return docs, enc, vecs, bm25


def _pipelines(world):
    docs, enc, vecs, bm25 = world
    hnsw = HNSWConfig(m=8, ef_construction=40, ef_search=64)
    ivf = IVFConfig(nlist=4, nprobe=4, pq_m=8, pq_nbits=4, train_size=1000)
    hybrid = HybridPipeline(enc, build_hnsw(vecs, 8, 40, 64), bm25, docs, candidate_k=20, rrf_k=60)

    def bm25_builder(t):
        return BM25Index.build(t, k1=0.9, b=0.4, method="lucene", stemmer="english")

    def partitioned(part):
        shards = build_shards(vecs, docs.texts, part, lambda v: build_hnsw(v, 8, 40, 64), bm25_builder, min_ann_size=50)
        return PartitionedPipeline(enc, part, shards, docs, n_probe=2, candidate_k=20, rrf_k=60)

    by_domain = partitioned(domain_partitions(docs.domains, vecs))
    by_kmeans = partitioned(kmeans_partitions(vecs, 3, 1000, 10, seed=0))
    return {
        "exact_dense": exact_dense.build(enc, vecs, docs),
        "ann_hnsw": ann_hnsw.build(enc, vecs, docs, hnsw),
        "ann_ivf": ann_ivf.build_flat(enc, vecs, docs, ivf, seed=0),
        "ann_ivfpq": ann_ivf.build_pq(enc, vecs, docs, ivf, seed=0),
        "bm25": BM25Pipeline(bm25, docs),
        "hybrid": hybrid,
        "partitioned_domain": by_domain,
        "partitioned_kmeans": by_kmeans,
        "full": RerankPipeline.build(by_domain, OverlapReranker(), docs, candidate_k=20),
    }


@pytest.fixture(scope="module")
def pipelines(world):
    return _pipelines(world)


QUERY = "roth ira contribution"


@pytest.mark.parametrize("name", [
    "exact_dense", "ann_hnsw", "ann_ivf", "ann_ivfpq", "bm25", "hybrid",
    "partitioned_domain", "partitioned_kmeans", "full",
])
def test_pipeline_contract(pipelines, world, name):
    docs = world[0]
    result = pipelines[name].search(QUERY, k=5)
    assert isinstance(result, SearchResult)
    assert 0 < len(result.hits) <= 5
    assert len(set(result.doc_ids)) == len(result.doc_ids)
    top_text = docs.texts[int(result.doc_ids[0][1:])]
    assert "roth ira" in top_text
    for stage in result.stages:
        assert stage.latency_ms >= 0
        assert stage.n_out <= stage.n_in


def test_stages_shrink_candidates_in_full_pipeline(pipelines, world):
    docs = world[0]
    result = pipelines["full"].search(QUERY, k=5)
    names = [s.name for s in result.stages]
    assert names == ["embed_query", "route", "dense", "bm25", "rrf", "rerank"]
    by = {s.name: s for s in result.stages}
    assert by["route"].n_out == 2
    assert by["dense"].n_in < len(docs)  # only routed partitions searched
    assert by["rerank"].n_in == len(result.reranker_in) <= 20
    assert by["rerank"].n_out == 5


def test_precomputed_vector_skips_embed_stage(pipelines, world):
    enc = world[1]
    q = Query(QUERY, enc.encode_queries([QUERY])[0])
    result = pipelines["hybrid"].search(q, k=5)
    assert "embed_query" not in [s.name for s in result.stages]
    assert result.doc_ids == pipelines["hybrid"].search(QUERY, k=5).doc_ids


def test_more_partitions_probed_means_more_docs_searched(pipelines):
    p = pipelines["partitioned_domain"]
    one = {s.name: s for s in p.with_n_probe(1).search(QUERY, 5).stages}
    three = {s.name: s for s in p.with_n_probe(3).search(QUERY, 5).stages}
    assert one["dense"].n_in < three["dense"].n_in
