from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(Strict):
    data_dir: Path = Path("data")
    cache_dir: Path = Path("cache")
    index_dir: Path = Path("indexes")
    results_dir: Path = Path("results")

    def resolve(self, root: Path) -> "PathsConfig":
        return PathsConfig(**{k: (v if v.is_absolute() else root / v) for k, v in self.__dict__.items()})


class EmbeddingConfig(Strict):
    model: str = "BAAI/bge-small-en-v1.5"
    dim: int = Field(384, gt=0)
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = Field(64, gt=0)
    shard_size: int = Field(8192, gt=0)
    max_seq_length: int = Field(512, gt=0)
    device: str = "auto"


class RerankerConfig(Strict):
    kind: str = "cross_encoder"
    model: str = "BAAI/bge-reranker-v2-m3"
    batch_size: int = Field(16, gt=0)
    max_length: int = Field(512, gt=0)
    use_cache: bool = True
    fp16: bool = True  # half precision on CUDA only; ~2x faster on a T4
    device: str = "auto"


class LabeledSetConfig(Strict):
    max_queries: int | None = None


class DataConfig(Strict):
    labeled: dict[str, LabeledSetConfig] = {
        "fiqa": LabeledSetConfig(),
        "scifact": LabeledSetConfig(),
        "nfcorpus": LabeledSetConfig(max_queries=50),
    }
    max_relevant_docs: int = Field(3500, gt=0)
    distractor_source: str = "msmarco"
    max_distractors: int = Field(1_000_000, ge=0)
    tiers: list[int] = [10_000, 100_000, 1_000_000]


class HNSWConfig(Strict):
    m: int = Field(32, gt=1)
    ef_construction: int = Field(200, gt=0)
    ef_search: int = Field(128, gt=0)


MIN_POINTS_PER_CENTROID = 39


class IVFConfig(Strict):
    nlist: int | None = None  # None -> nlist_factor * sqrt(N)
    nlist_factor: float = Field(4.0, gt=0)
    nprobe: int = Field(16, gt=0)
    pq_m: int = Field(48, gt=0)
    pq_nbits: int = Field(8, gt=0, le=16)
    train_size: int = Field(200_000, gt=0)

    def nlist_for(self, n: int) -> int:
        if self.nlist:
            return self.nlist
        # k-means needs ~39 training points per centroid (faiss warns below that)
        cap = max(1, min(n, self.train_size) // MIN_POINTS_PER_CENTROID)
        return max(1, min(cap, int(round(self.nlist_factor * n**0.5))))


class BM25Config(Strict):
    k1: float = Field(0.9, gt=0)
    b: float = Field(0.4, ge=0, le=1)
    method: str = "lucene"
    stemmer: str | None = "english"
    stopwords: str = "en"
    n_threads: int = 0


class PartitionConfig(Strict):
    strategy: str = "kmeans"  # kmeans | domain
    n_partitions: int = Field(16, gt=0)
    n_probe: int = Field(4, gt=0)
    kmeans_train_size: int = Field(200_000, gt=0)
    kmeans_niter: int = Field(20, gt=0)
    min_ann_size: int = Field(5_000, gt=0)


class PipelineConfig(Strict):
    candidate_k: int = Field(100, gt=0)
    final_k: int = Field(10, gt=0)
    rrf_k: int = Field(60, gt=0)
    first_stage_dense: str = "hnsw"  # hnsw | ivf | ivfpq | exact


class RuntimeConfig(Strict):
    faiss_threads: int = Field(1, gt=0)
    torch_threads: int = Field(4, gt=0)
    warmup_queries: int = Field(20, ge=0)


class Config(Strict):
    seed: int = 42
    paths: PathsConfig = PathsConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    data: DataConfig = DataConfig()
    hnsw: HNSWConfig = HNSWConfig()
    ivf: IVFConfig = IVFConfig()
    bm25: BM25Config = BM25Config()
    partitions: PartitionConfig = PartitionConfig()
    pipeline: PipelineConfig = PipelineConfig()
    runtime: RuntimeConfig = RuntimeConfig()


def load_config(path: str | Path | None = None, root: Path = ROOT) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = Config.model_validate(raw)
    return cfg.model_copy(update={"paths": cfg.paths.resolve(root)})
