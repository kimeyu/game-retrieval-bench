# Design: Retrieval Serving Layer & Load Characterization

*Status: draft (reconciled with interface contract v2) - Author: Michael Michalak - Date: 2026-06-14*

*Third project in the portfolio. Wraps the retrieval pipeline from the benchmark project (BM25 / dense / hybrid / rerank) in a production-shaped service and characterizes its behavior under load. Where the benchmark project's product was the offline evaluation, this project's product is the **serving performance analysis**.*

---

## 1. Goal

Take the retrieval pipeline and put it behind a real HTTP service, then answer the questions a team actually faces before putting retrieval in production:

1. **Latency:** What's the per-request latency distribution (p50/p95/p99) for each retrieval strategy, under realistic concurrency -- not single-request best case?
2. **Throughput & saturation:** How many requests/second can a single instance sustain before latency degrades, and *where* is the bottleneck (CPU-bound embedding? index lookup? reranker?)?
3. **The serving-cost tradeoff:** The benchmark project asked "which strategy is best per quality-vs-offline-cost." This asks the production follow-up: **which strategy is actually servable under a given latency budget?** A strategy that wins on nDCG but can't hold p95 < X ms under load is not the production choice -- and this project shows that with data.

This is the project where the infrastructure background shows in public. The first two projects are batch/CLI tools; none demonstrate serving, concurrency, or performance engineering -- the actual 12-year strength. This one does.

## 2. Portfolio framing (and what it implies)

Same framing as the prior projects, same consequences:

- **The measurement is the product.** A FastAPI wrapper is not interesting on its own; thousands exist. The contribution is the rigorous load characterization and the production-readiness analysis -- p50/p95/p99 under controlled concurrency, the saturation curve, the identified bottleneck, and the honest "what breaks at scale and why."
- **Reproducible on commodity hardware.** CPU-only, runs in one container, no GPU, no cloud account required to reproduce the core. Load tests runnable locally against the containerized service.
- **Thesis continuity.** The portfolio's through-line is *cost-aware AI engineering*. Project 1: don't pay for the LLM when a deterministic parser suffices. Project 2: don't pay for dense embeddings when BM25 suffices; measure when each wins. Project 3: serving cost (latency, throughput, resource saturation) is the cost that decides what's actually deployable. Same point of view, third lens.
- **Messy findings get surfaced.** If the reranker is the bottleneck, if p99 has a fat tail, if throughput is lower than expected -- that's reported, with the diagnosis, not hidden.

## 3. What it serves

The benchmark project's retrieval pipeline, exposed as an HTTP API. The service builds its index in-process at startup (BM25 index, dense corpus embeddings, optional reranker model -- see Sec 4 / Sec 10 and the interface contract Sec 4) and answers query requests. Strategy is selectable per request so the load tests can compare strategies through the *same* serving path (apples-to-apples -- same framework overhead, same serialization cost).

**Endpoints (minimal, deliberate):**

- `POST /search` -- body: `{query, strategy, k}`; returns ranked results with scores. The core path under test.
- `GET /healthz` -- liveness/readiness; returns 200 once the in-process index build has completed. Standard, and needed for honest load-test warmup.
- `GET /metrics` -- basic in-process counters (request count, per-strategy latency histogram). Enough to corroborate the external load-test numbers; **not** a full observability stack (see non-goals).

## 4. Serving concerns implemented (the substance)

These are the production-shaped concerns that make the service real rather than a toy, each chosen because it's measurable and demonstrates a specific competence:

- **Async request handling.** FastAPI + async, with CPU-bound retrieval work dispatched to a worker pool/threadpool so the event loop isn't blocked. The interaction between async I/O and CPU-bound ML work is a real engineering subtlety worth getting right and discussing -- naive `async def` around blocking CPU work serializes everything and tanks throughput; the writeup explains the choice.
- **Caching.** An in-process LRU cache keyed on `(query, strategy, k)`. Demonstrates cache hit/miss latency delta and raises the right question in the writeup: what's the realistic hit rate for a search workload (lower than for, say, a static-content API), and does caching help or just add memory pressure? Honest analysis over reflexive "add a cache."
- **Rate limiting.** A simple token-bucket limiter per client. Demonstrates the concern; the writeup notes how this would move to a shared store (e.g. Redis) in a multi-instance deployment -- flagged, not built.
- **Graceful degradation under load (load-shed by strategy routing).** A synchronous search call cannot be cheaply cancelled mid-flight, so degradation is *upfront routing*, not mid-request fallback: the service holds a soft latency budget and a circuit-breaker on observed p95, and under budget pressure routes *new* `hybrid_rerank` requests to `hybrid` instead (dropping the expensive rerank stage), labeling those responses `degraded = True` in its own logging/metrics. This trades result quality for latency exactly when load is highest -- a real tradeoff the writeup measures (the nDCG cost of shedding rerank, on the games qrels where the in-domain quality delta actually lives) rather than just asserts. Note the benchmark's bake-off finding: the cheap reranker can be neutral-or-negative, so shedding it may cost little quality -- which is itself a finding, not a foregone loss. The pipeline returns `pre_rerank_results` for `hybrid_rerank` for free (the fused shortlist is already computed before reranking); in v1 it is informational, reserved so a future internal soft-budget could self-degrade without a contract change. Per-request timeouts still apply as a backstop for genuine hangs.
- **Containerization.** Single Dockerfile; the service builds its index in-process at startup (corpus + models packaged or fetched per profile -- see the corpus-profile note) and runs anywhere. Reproducibility and a real deployment artifact. For the public SciFact profile, bake the persisted dense-embedding matrix into the image so the default clone-and-run is fast rather than incurring the multi-minute cold start (interface contract Appendix A keeps this slice even if the general persistence layer is trimmed).
- **Structured logging.** Per-request structured logs (query hash, strategy, latency, cache hit, degraded flag). Enough to diagnose the load-test results.

## 5. Load characterization (the deliverable)

The analysis is the point. Using a load-testing tool (see Sec 9 open questions for current tool choice), against the containerized service on commodity CPU:

- **Latency distribution per strategy** at fixed concurrency: p50, p95, p99, max. Reported per strategy (BM25 / dense / hybrid / hybrid+rerank), through the identical serving path.
- **Saturation curve:** sweep concurrency / request rate upward; plot throughput (req/s) and p95 latency vs. offered load. Identify the knee -- the point where latency degrades nonlinearly -- for each strategy.
- **Bottleneck attribution:** using the per-stage timing the pipeline emits (`stage_timings_ms`; interface contract Sec 6), attribute where time goes under load (embedding compute vs. index search vs. rerank vs. framework overhead). NOTE this per-stage instrumentation is net-new benchmark-side work (interface contract Appendix A task 2), not pre-existing -- it is this project's differentiator, so it is REQUIRED, not a trim candidate. State which resource saturates first (almost certainly CPU on the embedding/rerank stages).
- **Cache effect:** hit vs. miss latency, and a realistic-hit-rate sensitivity note.
- **The production-readiness synthesis:** for a hypothetical latency SLO (e.g. p95 < 200 ms), which strategies qualify at what throughput per instance, and what it would take to serve the others (the scaling discussion -- prose, grounded in the measured numbers).

## 6. Architecture sketch

```
client --> rate limiter --> admission control --> FastAPI async handler --> cache --hit--> response
                                  |                                            |miss
       under p95 budget pressure: |                                            v
       route hybrid_rerank        |                                  worker pool (CPU-bound)
       -> hybrid (shed rerank,    |                                            |
       mark degraded)             |               retrieval pipeline (imported from benchmark project):
                                  |               BM25 / dense / RRF fuse / optional rerank
                                  |               (per-request timeout = hang backstop only)
                                  v                                            v
                            structured log  <-----------------  response (+ pre_rerank_results) + metrics
```

Degradation is an admission-time strategy choice (route to the cheaper strategy under budget pressure), not a mid-pipeline cancellation -- a synchronous call cannot be cheaply interrupted once dispatched. The retrieval pipeline is imported as a dependency from the benchmark project, not reimplemented -- the serving layer is genuinely just the serving layer. This keeps the boundary clean and demonstrates packaging discipline.

## 7. Reproducibility

- Core service + load tests: CPU-only, single container, no GPU, no key (the default public profile serves SciFact), no cloud.
- One command to build the image, one to run the service, one to run the load test against it.
- Load-test configs and the raw result outputs committed, so the percentile numbers in the README are auditable and recomputable.
- Run manifest records: hardware the numbers were produced on (CPU model, core count, RAM), tool versions, concurrency settings, and the torch intra-op thread setting (Sec 9.2). **Latency numbers are hardware-specific and stated as such** -- the *shape* (relative strategy ordering, saturation behavior) is the portable finding, not the absolute milliseconds.

## 8. Non-goals (derived from Sec 2 -- these are the scope-creep guardrails)

Explicitly **out of scope**. Building any of these is scope creep and threatens the deadline:

- **No authentication / user system.** Rate limiting is per-client-identifier (e.g. a header), not a real auth system. Real auth is a documented non-goal.
- **No horizontal scaling / orchestration.** Single instance, single container. No Kubernetes, no load balancer, no multi-node. The scaling story is *analysis in prose*, grounded in single-instance numbers -- not built.
- **No external datastore.** Cache and rate-limit state are in-process. The "this moves to Redis when multi-instance" point is *noted*, not implemented.
- **No full observability stack.** A `/metrics` endpoint with basic counters, yes. Prometheus + Grafana + tracing, no.
- **No model-serving optimization.** No quantization, ONNX export, dynamic batching, or dedicated inference server (Triton/TGI). These are named as the obvious next levers in the writeup; none are built.
- **No frontend / UI.** API only. (A `curl` example in the README suffices.)
- **No cloud deployment.** Runs locally / in a container. Deployability is demonstrated by the container; actual cloud hosting is out of scope.
- **No autoscaling / dynamic resource management.**

The discipline: anything that smells like "make it production-grade for real" past the single-instance, single-container, measured-and-analyzed bar is deferred to the writeup as analysis, not built as code.

## 9. Open questions (resolve at build time, with current info)

1. **Load-testing tool.** Verify the current preferred Python-friendly load-testing tool at build time rather than defaulting to a remembered one -- this space has churn. Candidates to evaluate: a scriptable HTTP load tester that reports percentiles natively. Pick one, pin its version.
2. **Worker-pool sizing.** The right thread-pool size for CPU-bound retrieval on the test hardware -- a *thread* pool, not a process pool (per-process model copies would blow memory; interface contract Sec 4). Determined empirically: roughly core-count-bound with torch pinned to one intra-op thread (`torch.set_num_threads(1)`) so request concurrency, not torch's internal OMP threads, controls parallelism -- otherwise N workers x N torch threads oversubscribes the CPU and the saturation curve measures thread contention rather than the pipeline. This pin raises single-request latency (no per-request intra-op parallelism); that tradeoff is itself a measured, framed result, not hidden.
3. **Which strategies to include in the rerank-under-load test.** Reranking is the expensive stage; confirm the corpus/shortlist sizes keep its load test meaningful but not the only story.
4. **Cache eviction policy / size.** Set based on memory headroom on the test machine; recorded in the manifest.

## 10. Done definition (the hard stop)

The project is **done -- ship it** when all of the following are true. Not before (that's incomplete); not after (that's scope creep eating the deadline):

1. Service runs in a single container, builds its index in-process at startup, marks `/healthz` ready only after load completes, and answers `POST /search` for all strategies, with `/metrics` live.
2. Async handling, in-process cache, per-client rate limiting, load-shed-by-routing degradation (route `hybrid_rerank` -> `hybrid` under p95 budget pressure, labeled `degraded`), per-request timeout as a hang backstop, and structured logging are all implemented and working.
3. Load characterization is complete and committed: per-strategy p50/p95/p99 at fixed concurrency, a saturation curve per strategy, bottleneck attribution (per-stage timing), and the cache-effect measurement -- all reproducible from committed configs.
4. README includes: what it is, how to build/run/load-test in three commands, the results with the hardware caveat, a "what this is not" section mirroring the non-goals, and the production-readiness synthesis (which strategy is servable under what SLO, and the scaling discussion as prose).
5. The retrieval pipeline is imported from the benchmark project, not duplicated.

**Target: complete to the above bar with at least several days of buffer before the end-of-June application trigger** -- leaving room for resume integration and the cheaper prep items. If a tradeoff arises between hitting the full non-goal-respecting scope and the deadline, the deadline wins and the thinnest item (most likely the saturation sweep's breadth, or the cache sensitivity analysis) gets trimmed first -- explicitly, in the writeup, as a stated limitation.
