# game-retrieval-bench

CPU-only retrieval-strategy benchmark over a RAWG video-game corpus: BM25, dense
embeddings, RRF hybrid, and cross-encoder reranking, with a quality-vs-cost
Pareto analysis. Design: `docs/plan/retrieval-bench-design.md`.

Status: in development (Phase 1, corpus pipeline).

Data provided by the RAWG Video Games Database API (https://rawg.io/). RAWG data
is not redistributed here; this repo commits game IDs and a fetch script, and a
free RAWG key materializes the corpus locally.
