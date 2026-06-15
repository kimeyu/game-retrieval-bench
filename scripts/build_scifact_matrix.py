"""Build and persist the SciFact dense embedding matrix for the fast-start serving image.

SLOW: embeds the whole SciFact corpus (~5183 docs) once on CPU -- run in the BACKGROUND.
The output (embeddings.npy + doc_ids.json + manifest.json) is a BUILD ARTIFACT: the serving
project (P3) bakes it into its SciFact Docker image and passes the directory as
dense_matrix_path so cold start is seconds (only the query embedder loads, not the corpus
encode). It is reproducible from this script -- do NOT commit it to git.

Usage:
    py -3 scripts/build_scifact_matrix.py [OUT_DIR]   # default: data/cache/scifact_dense
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np

from game_retrieval_bench.bench.strategies import DEFAULT_EMBEDDING
from game_retrieval_bench.eval.datasets import load_scifact
from game_retrieval_bench.retrieval.dense import SentenceTransformerEmbedder
from game_retrieval_bench.serving import dense_corpus_hash


def main(out_dir: str = "data/cache/scifact_dense") -> int:
    corpus, _, _ = load_scifact()
    doc_ids = list(corpus.keys())
    print(f"embedding {len(doc_ids)} SciFact docs with {DEFAULT_EMBEDDING} (slow)...", flush=True)
    embedder = SentenceTransformerEmbedder(DEFAULT_EMBEDDING)
    matrix = np.asarray(embedder.encode([corpus[d] for d in doc_ids]), dtype=np.float32)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", matrix)
    (out / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    manifest = {
        "embedding_model": DEFAULT_EMBEDDING,
        "corpus_hash": dense_corpus_hash(doc_ids),
        "doc_count": len(doc_ids),
        "dim": int(matrix.shape[1]),
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: matrix {matrix.shape}, {len(doc_ids)} doc_ids, manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "data/cache/scifact_dense"))
