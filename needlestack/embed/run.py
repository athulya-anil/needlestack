"""Embed the first N docs of the master ordering (and optionally the baseline FiQA corpus).

    python -m needlestack.embed.run --n 1000000 --baseline-fiqa --batch-size 256
    python -m needlestack.embed.run --baseline-fiqa --device xla --batch-size 128   # FiQA only, on a TPU
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from needlestack.config import Config, EmbeddingConfig, load_config
from needlestack.data.prepare import prepare
from needlestack.embed.encoder import STEncoder
from needlestack.embed.sharded import embed_corpus
from needlestack.embed.xla import XLAEncoder
from needlestack.hardware import hardware_info

log = logging.getLogger("needlestack.embed")

BASELINE_DIR = Path(__file__).resolve().parents[2] / "baseline"


def make_encoder(cfg: EmbeddingConfig) -> STEncoder | XLAEncoder:
    if cfg.device == "xla":
        return XLAEncoder(cfg)
    return STEncoder(cfg)


def embedding_dir(cfg: Config) -> Path:
    slug = cfg.embedding.model.replace("/", "__")
    return cfg.paths.cache_dir / "embeddings" / slug / f"seed{cfg.seed}_d{cfg.data.max_distractors}"


def embed_master(cfg: Config, encoder: STEncoder, n: int) -> dict:
    prepared = prepare(cfg)
    docs = prepared.docs(n)
    t0 = time.perf_counter()
    embed_corpus(list(docs.ids), list(docs.texts), embedding_dir(cfg), encoder, cfg.embedding)
    return {"n_docs": n, "seconds": round(time.perf_counter() - t0, 1)}


def embed_baseline_fiqa(cfg: Config, encoder: STEncoder) -> dict:
    import pandas as pd

    from needlestack.data.beir import load_beir

    fiqa_dir = BASELINE_DIR / "data" / "fiqa"
    if not (fiqa_dir / "corpus.parquet").exists():
        load_beir("fiqa", cfg.paths.data_dir)  # downloads the BeIR FiQA files
        fiqa_dir.mkdir(parents=True, exist_ok=True)
        for name in ("corpus", "queries", "qrels"):
            src = cfg.paths.data_dir / "beir" / "fiqa" / f"{name}.parquet"
            (fiqa_dir / f"{name}.parquet").write_bytes(src.read_bytes())
    corpus = pd.read_parquet(fiqa_dir / "corpus.parquet")
    t0 = time.perf_counter()
    embed_corpus(corpus["_id"].tolist(), corpus["text"].tolist(), BASELINE_DIR / "indexes" / "dense", encoder, cfg.embedding)
    return {"n_docs": len(corpus), "seconds": round(time.perf_counter() - t0, 1)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # per-request download logs
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=0, help="embed the first N docs of the master ordering (0 = skip)")
    ap.add_argument("--baseline-fiqa", action="store_true", help="also embed the baseline FiQA corpus")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None, help="auto | cpu | cuda | mps | xla (TPU)")
    args = ap.parse_args()
    if args.n < 0:
        ap.error("--n must be >= 0")
    if args.n == 0 and not args.baseline_fiqa:
        ap.error("nothing to do: pass --n N and/or --baseline-fiqa")

    cfg = load_config(args.config)
    overrides = {k: v for k, v in {"batch_size": args.batch_size, "device": args.device}.items() if v}
    if overrides:
        cfg = cfg.model_copy(update={"embedding": cfg.embedding.model_copy(update=overrides)})
    encoder = make_encoder(cfg.embedding)

    report = {"hardware": hardware_info(), "device": encoder.device, "batch_size": cfg.embedding.batch_size}
    if args.baseline_fiqa:
        report["baseline_fiqa"] = embed_baseline_fiqa(cfg, encoder)
    if args.n:
        report["master"] = embed_master(cfg, encoder, args.n)
    for key in ("baseline_fiqa", "master"):
        if key in report:
            report[key]["docs_per_s"] = round(report[key]["n_docs"] / max(report[key]["seconds"], 1e-9), 1)

    out = cfg.paths.results_dir / f"embed_throughput_{encoder.device}_n{args.n}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s: %s", out, json.dumps(report))


if __name__ == "__main__":
    main()
