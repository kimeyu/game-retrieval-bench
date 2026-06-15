# Interface Contract: Retrieval Pipeline <-> Serving Layer

Status: draft v2 - Author: Michael Michalak - Date: 2026-06-14
(Supersedes the 2026-06-13 draft. v2 reconciles the contract with the benchmark
project's actual implementation and resolves the open degradation/persistence/enum
questions. Changes are summarized in Appendix B.)

Shared by two projects built in parallel:
- Benchmark project (provider): implements the retrieval pipeline.
- Serving project (consumer): wraps the pipeline in an HTTP service and load-tests it.

This note pins the boundary between them so the two can be built independently and
integrated by a swap. Both sessions must build to THIS contract. If either side needs
to change it, change it here first and re-share.

The serving project builds against a STUB that conforms to this contract until the real
pipeline is ready; integration is then a one-import swap of the stub for the real
load_pipeline. The swap is genuinely one import because both sides import the SAME
type/Protocol definitions from the benchmark package (Sec 1, Sec 9).

--------------------------------------------------------------------------------

## 0. Corpus profiles (which corpus is served)

The benchmark project deliberately runs two corpus tracks, for licensing reasons that
flow through to serving:

- SciFact (default, public). Keyless; BEIR/SciFact is redistributable for research.
  5183 docs -- a slightly heavier, more interesting load than the game corpus. THIS is
  the corpus the published container and the reproducible load tests serve. "Runs
  anywhere, no key, reproducible" is true only for this profile.
- RAWG game corpus (local, bring-your-own-key). RAWG prohibits redistributing the game
  text, so the benchmark repo commits only IDs + a fetch script, never the descriptions.
  A serving image for this profile fetches the corpus at build/run time with the user's
  own free RAWG key and is NEVER published with the data baked in. This is a documented
  local variant, not the default.

The pipeline is corpus-agnostic: the same RetrievalPipeline serves either profile. The
load-characterization findings (relative strategy ordering, saturation shape) are the
portable result; absolute latency is corpus- and hardware-specific (Sec 4).

## 1. The call

The pipeline exposes a single synchronous search entry point. Both projects are Python.

    class RetrievalPipeline(Protocol):
        def search(self, query: str, strategy: str, k: int) -> SearchResponse:
            ...

- The Protocol and the SearchResult / SearchResponse dataclasses live in the benchmark
  package at `game_retrieval_bench.serving`. Both the real pipeline AND the serving
  project's stub import these exact definitions, so the types cannot drift.
- search() is SYNCHRONOUS and CPU-bound. The serving layer is responsible for
  dispatching it off the event loop (worker/thread pool). The pipeline does not need
  to be async-aware.
- search() must be safe to call concurrently from multiple workers after init (Sec 4).

## 2. Inputs

- query: str. Raw user query text. Non-empty; the pipeline may assume non-empty
  (serving layer validates and rejects empty queries before calling).
- strategy: str. One of the fixed public enum in Sec 5.
- k: int. Number of results to return, k >= 1. Pipeline returns min(k, corpus_size).

## 3. Output: SearchResponse

    @dataclass(frozen=True)
    class SearchResult:
        game_id: str       # stable corpus ID, joins back to corpus + qrels
        score: float       # strategy-specific relevance score (higher = better)
        rank: int          # 1-based final rank within this response
        title: str         # human-readable, for logging/debugging/eyeballing

    @dataclass(frozen=True)
    class SearchResponse:
        results: list[SearchResult]                    # length <= k, sorted by rank asc
        strategy_used: str                             # echoes the public strategy run
        stage_timings_ms: dict[str, float]             # see Sec 6 -- REQUIRED
        degraded: bool = False                         # see Sec 7
        pre_rerank_results: list[SearchResult] | None = None  # see Sec 7

- results is the authoritative ranked list the service returns to the client.
- game_id must be the SAME identifier used by the corpus and the qrels judgments, so
  serving responses are traceable back to eval data. (Benchmark impl keys docs on
  str(record.id); the serving join uses the same string IDs.)
- score is STRATEGY-SPECIFIC and NOT comparable across strategies: bm25 raw scores,
  dense cosine in [-1, 1], the hybrid score is positional (not a similarity), rerank is
  a cross-encoder logit. Use it for within-response ordering and eyeballing only; never
  compare scores between strategies.

## 4. Initialization / lifecycle

- Index construction (BM25 index, dense corpus embeddings, reranker model) is EXPENSIVE
  and happens ONCE at startup, not per request.
- v1 builds the index IN PROCESS at startup -- there is no pre-serialized index format.
  The factory loads the corpus and constructs the retrievers:

      def load_pipeline(
          corpus_path: str | Path | None = None,   # defaults to the pinned corpus
          *, device: str = "cpu",
      ) -> RetrievalPipeline:
          ...

- Cold start cost: dense embedding of the whole corpus dominates (order of minutes on
  commodity CPU for the SciFact profile). The serving layer must mark /healthz ready
  only AFTER load_pipeline returns, and set container start-probe timeouts accordingly.
  This is paid once per process launch, not per request, so it does not affect the
  load-test numbers.
- OPTIONAL accelerator (build only if time allows): persist just the dense embedding
  matrix (embeddings.npy + doc_ids.json + a manifest of model names and corpus hash) so
  repeated launches during load-test iteration are instant. BM25 re-indexes cheaply and
  models come from the HF cache, so the embedding matrix is the only thing worth caching.
  For the SciFact profile this cache may be baked into the image (redistributable) -- keep
  this slice even if the general accelerator is trimmed (Appendix A), so the default
  clone-and-run stays fast; for the RAWG profile it stays local.
- Version pin: load_pipeline records (and, if a persisted cache is present, asserts) the
  corpus manifest hash, so the served game_ids cannot silently drift from the qrels.
- device defaults to "cpu" and MUST fail loud if a non-CPU device is requested (no silent
  slow fallback). The benchmark impl enforces CPU via assert_cpu() in the embedder;
  load_pipeline also rejects device != "cpu" early.
- Concurrency / threading model (load-bearing for the serving deliverable): the serving
  layer reuses a SINGLE pipeline instance across a bounded THREAD pool (not a process
  pool -- per-process model copies would blow memory). It MUST pin torch to one intra-op
  thread (torch.set_num_threads(1)) at startup so request concurrency, not torch's
  internal OMP threads, controls parallelism. Without this, N workers x N torch threads
  oversubscribes the CPU and the saturation curve measures thread contention rather than
  the pipeline. A concurrency smoke test (N parallel searches must equal serial results)
  establishes thread-safety; numpy/bm25s paths are read-only, the torch forward pass is
  GIL-safe.

## 5. Strategy enum (public literals)

The public, contract-facing strategy strings -- both sides hard-code these exactly:

    "bm25"          # lexical only
    "dense"         # dense embeddings only
    "hybrid"        # BM25 + dense, RRF-fused, NO rerank
    "hybrid_rerank" # hybrid then cross-encoder rerank of the shortlist

Internal alias note: the benchmark's offline eval code (and its committed result files)
name the last two "fused" and "reranked". The serving adapter in
`game_retrieval_bench.serving` maps hybrid->fused and hybrid_rerank->reranked. The public
API and the contract use the conventional names; the internal eval names are unchanged.

If an unknown strategy string arrives, the pipeline raises ValueError; the serving layer
catches it and returns HTTP 400 (never a 500, never a silent default).

## 6. Per-stage timings (bidirectional requirement)

This is the requirement the SERVING project places BACK ON the benchmark project, and the
reason this contract is needed in both directions. NOTE: the benchmark v1 measures only
whole-call latency; per-stage instrumentation is explicit benchmark-side work (Appendix A,
task 2). Until it lands, the stub and a coarse interim impl report a single "search" key;
the FIXED target schema below is what the integrated pipeline must emit.

- Every SearchResponse MUST include stage_timings_ms, wall-clock milliseconds per internal
  stage that ran. Fixed keys per strategy (no other keys):

      bm25           -> {"bm25"}
      dense          -> {"dense_embed", "dense_search"}
      hybrid         -> {"bm25", "dense_embed", "dense_search", "fuse"}
      hybrid_rerank  -> {"bm25", "dense_embed", "dense_search", "fuse", "rerank"}

  Splitting dense_embed (query encode) from dense_search (vector scan) is deliberate --
  it is exactly the embedding-compute-vs-index-lookup distinction the serving project's
  bottleneck attribution needs.
- The benchmark adds a search_timed() path that wraps the existing stage seams; the
  current eval search() is left untouched so committed numbers do not move.

## 7. Timeout / graceful degradation

The serving layer offers a slow-but-correct degraded result instead of failing when
reranking is too slow under load. A sync call cannot be cancelled mid-flight cheaply, so
degradation is LOAD-SHEDDING BY STRATEGY ROUTING, not mid-request cancellation:

- The serving layer owns a soft latency budget and a circuit-breaker on observed p95.
  Under budget pressure it routes NEW requests to "hybrid" instead of "hybrid_rerank" and
  labels those responses degraded = True in its OWN logging/metrics. This is the v1
  degradation mechanism.
- For strategy == "hybrid_rerank", the pipeline ALSO returns the pre-rerank fused ranking
  in pre_rerank_results. This is FREE -- the fused shortlist is already computed inside
  the reranked path before reranking -- so the field is always populated for that
  strategy. In v1 it is informational (the serving layer degrades by routing, not by
  consuming this field); it exists so a future internal soft-budget can self-degrade
  without a contract change.
- The pipeline itself sets degraded = False always; "degraded" as a request outcome is a
  serving-side concept (the pipeline does not know the budget).

For all other strategies, pre_rerank_results is None.

(Resolves the prior contradiction: the earlier serving design said "if the reranker stage
exceeds budget, fall back mid-request," which a sync call cannot do. Degradation is upfront
routing; the serving design Sec 4 wording is updated to match.)

## 8. Errors at the boundary

- Empty/whitespace query: serving layer rejects with 400 BEFORE calling the pipeline.
- Unknown strategy: pipeline raises ValueError -> serving layer returns 400.
- k < 1: serving layer rejects with 400 (the pipeline also defends with ValueError).
- Pipeline raises any other exception: serving layer returns 500, logs the error with the
  query hash (not the raw query) and strategy. The pipeline should fail loud, never return
  a plausible-but-wrong empty result silently.

## 9. The stub (for parallel development)

The serving project builds against a stub implementing RetrievalPipeline. The stub
IMPORTS SearchResult / SearchResponse / RetrievalPipeline from
`game_retrieval_bench.serving` (it does not redefine them), and only fakes behavior:

- load_pipeline-equivalent returns immediately (no real indices/models).
- search() returns k canned SearchResult rows with descending fake scores and correct
  1-based ranks.
- search() sleeps a configurable, per-stage amount and reports those sleeps as
  stage_timings_ms using the Sec 6 keys -- so the serving layer's worker-pool behavior,
  timeout/degrade routing, and load tests can be exercised realistically (e.g. set
  "rerank": 60ms to stress the degrade path).
- The stub honors the public strategy enum and the error cases in Sec 8.

Integration = replace the stub's load_pipeline with the real one from
`game_retrieval_bench.serving`; nothing else in the serving layer changes if both sides
honored this contract.

## 10. What is NOT in this contract (left to each project)

- How the pipeline implements retrieval internally (indices, models, fusion math).
- How the serving layer implements async dispatch, caching, rate limiting, logging.
- Corpus construction and qrels format (benchmark project's concern, except that game_id
  must match -- Sec 3 -- and the corpus profile choice -- Sec 0).
- The HTTP request/response JSON schema (serving project's concern; it maps to/from
  SearchResponse internally).

--------------------------------------------------------------------------------

## Appendix A: benchmark-side work required before real integration

The serving project can start immediately against the stub. These tasks must land on the
benchmark side before the stub is swapped for the real load_pipeline:

1. [DONE] game_retrieval_bench/serving.py: the Protocol, dataclasses, load_pipeline
   (in-process build), and the adapter mapping ScoredDoc -> SearchResult (title join,
   1-based rank, public<->internal strategy names, pre_rerank_results population). Timing
   is still coarse -- the per-stage breakdown is task 2.
2. [DONE] search_timed() per-stage instrumentation on the leaf retrievers and
   TwoStagePipeline, emitting the Sec 6 key schema; wired through serving.py (the coarse
   "search" placeholder is gone). search() left untouched, so eval numbers do not move.
   The serving project's bottleneck-attribution deliverable can now use REAL per-stage
   timings, not stub-only.
3. [DONE] SciFact serving profile: load_scifact_pipeline() in serving.py reuses load_scifact
   for the corpus (text identical to eval) + clean titles from ir_datasets; the dense-matrix
   manifest (model + corpus_hash + doc_count) is the version pin.
4. [DONE] Concurrency smoke test (test_serving_concurrency.py: concurrent search == serial)
   + the torch-thread pin guidance recorded in the serving.py docstring (Sec 4).
5. [SciFact slice DONE; general accelerator OPTIONAL/PENDING] dense-embedding persistence
   (Sec 4): DenseRetriever takes an optional precomputed (matrix, doc_ids); build_strategies
   threads precomputed_dense; build_pipeline takes dense_matrix_path and fail-loud-validates
   the manifest; scripts/build_scifact_matrix.py generates embeddings.npy + doc_ids.json +
   manifest.json. The SciFact-image slice (carve-out below) is DONE; a general RAWG-side
   persistence layer remains optional.

If the deadline tightens, trim in this order: drop the GENERAL persistence layer (task 5),
then 4's automation (keep the manual check). EXCEPTION -- keep the narrow slice that
persists the SciFact embedding matrix and bakes it into the public image, so the default
clone-and-run is fast: a multi-minute cold start is a worse first impression for a casual
evaluator than that slice costs to keep. 1-3 are required for any real integration.

## Appendix B: what changed from the 2026-06-13 draft

- Sec 4: dropped the fictional index_dir / pre-built-index loading; v1 builds in process
  at startup, with persistence demoted to an optional accelerator. Added cold-start,
  version-pin, and the torch-thread / shared-instance concurrency model.
- Sec 5: public enum stays hybrid/hybrid_rerank; documented the adapter's mapping to the
  benchmark's internal fused/reranked (which the prior draft's "both sides hard-code these
  exact strings" claim had already silently violated).
- Sec 6: turned the "e.g." timing example into a FIXED per-strategy key schema, and
  flagged stage timing as net-new benchmark work rather than something already provided.
- Sec 7: resolved the degradation contradiction -- load-shed by upfront strategy routing
  (not mid-flight cancellation); pre_rerank_results is free and always populated for
  hybrid_rerank, informational in v1.
- Sec 1/9: pinned the Protocol + dataclasses to game_retrieval_bench.serving so the stub
  and the real impl share types; "one-line swap" is now accurate.
- New Sec 0: corpus profiles -- SciFact is the default public/redistributable corpus; the
  RAWG game corpus is a local, key-gated variant never published with data.
- New Sec 3 note: scores are not comparable across strategies.
- New Appendix A: the benchmark-side work the contract actually requires.
