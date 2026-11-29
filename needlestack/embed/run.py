"""Embed the first N docs of the master ordering.

    python -m needlestack.embed.run --n 1000000 --device cuda --batch-size 256
    PJRT_DEVICE=TPU python -m needlestack.embed.run --n 1000000 --device xla --batch-size 256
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


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # per-request download logs
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, required=True, help="embed the first N docs of the master ordering")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None, help="auto | cpu | cuda | mps | xla (TPU)")
    args = ap.parse_args()
    if args.n <= 0:
        ap.error("--n must be positive")

    cfg = load_config(args.config)
    overrides = {k: v for k, v in {"batch_size": args.batch_size, "device": args.device}.items() if v}
    if overrides:
        cfg = cfg.model_copy(update={"embedding": cfg.embedding.model_copy(update=overrides)})
    encoder = make_encoder(cfg.embedding)

    report = {"hardware": hardware_info(), "device": encoder.device, "batch_size": cfg.embedding.batch_size}
    master = embed_master(cfg, encoder, args.n)
    report["master"] = {**master, "docs_per_s": round(master["n_docs"] / max(master["seconds"], 1e-9), 1)}

    out = cfg.paths.results_dir / f"embed_throughput_{encoder.device}_n{args.n}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s: %s", out, json.dumps(report))


if __name__ == "__main__":
    main()
