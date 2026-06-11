# Design: Retrieval Strategy Benchmark (Video Game Corpus)

*Status: design | Author: Michael Michalak | Date: 2026-06-10*

---

## 0. Decisions resolved (2026-06-10)

The following open points were resolved during a design-refinement pass and are reflected in the sections below. Recorded here for traceability; fast-moving picks cite dated sources for the run manifest.

1. **Relevance judgments -> pooled, blind.** Run all strategies first, pool the union of each strategy's top-*k* per query, and judge that pool *without* seeing which strategy surfaced each doc. This avoids the pooling bias in which a single annotator only finds lexically-surfaceable relevant docs and thereby systematically under-credits dense retrieval on exactly the buckets it is meant to win. (Standard TREC methodology.)
2. **Relevance scale -> graded 0-2** (`0` not relevant, `1` relevant, `2` highly relevant). Keeps nDCG@10 a genuine graded metric while staying tractable for a single annotator. Requires a short written rubric for consistency.
3. **Corpus commit -> IDs + manifest + fetch script only.** RAWG's [Terms of Service](https://rawg.io/terms) prohibit data redistribution, so `description_raw` and other fetched text are **not** committed. See Sec. 3.4 / Sec. 7 for the resulting two-track reproducibility story.
4. **Correctness dataset -> SciFact** (primary), NFCorpus available as an optional stretch sanity dataset. See Sec. 4.1.
5. **Embedding model -> `bge-small-en-v1.5`** default, `all-MiniLM-L6-v2` reproducibility floor, with a SciFact bake-off and `EmbeddingGemma-300M` reported as a heavier-local Pareto point. See Sec. 5.1.
6. **Cross-encoder reranker -> `cross-encoder/ms-marco-MiniLM-L-6-v2`** default, with a bake-off and a fenced quality ceiling. See Sec. 5 / Sec. 5.1.

Sources for the fast-moving picks: BEIR baselines -- [Thakur et al., BEIR](https://www.researchgate.net/publication/350992153_BEIR_A_Heterogenous_Benchmark_for_Zero-shot_Evaluation_of_Information_Retrieval_Models); embedding rankings -- [MTEB leaderboard, March 2026](https://awesomeagents.ai/leaderboards/embedding-model-leaderboard-mteb-march-2026/); reranker comparison -- [Reranker benchmark, 2026](https://aimultiple.com/rerankers).

---

## 1. Goal

Build an honest, reproducible benchmark that compares retrieval strategies -- lexical (BM25), dense (neural embeddings), hybrid (rank fusion), and a two-stage variant with cross-encoder reranking -- on a video-game metadata corpus, and reports **not just which strategy wins, but where each earns its keep and what it costs**.

The headline questions:

1. **Quality:** How do the strategies rank against each other on standard IR metrics (recall@k, MRR, nDCG@10)?
2. **Where each wins:** Does the expected split hold -- lexical dominating exact-term / rare-entity queries, dense dominating paraphrase / conceptual queries -- and does hybrid + reranking recover the best of both?
3. **Cost:** Once index-build time, query latency (p50/p95), and memory/compute cost are priced in, is the highest-quality strategy actually the right production choice?

The third question is the differentiator. Most retrieval write-ups stop at quality metrics. This one treats cost as a first-class axis and produces a quality-vs-cost Pareto view.

## 2. Portfolio framing (and what it implies)

This is a portfolio artifact, not a production system. That framing drives several decisions deliberately:

- **Reproducibility outranks peak quality.** The core benchmark must run on commodity CPU hardware with no GPU and no *paid* key. The correctness track (Sec. 4.1) is fully keyless and zero-setup; the custom-corpus track needs only a one-time *free* RAWG fetch, after which everything is cached (the redistribution constraint forces this split -- see Sec. 3.4 / Sec. 7). Higher-quality *paid* API models are supported but fenced as an optional, documented extension.
- **Measurement is the product.** The retrieval strategies are well-known; the contribution is the *evaluation harness* and the analysis it enables. The harness must outlive any specific model -- model leaderboards reshuffle every few months, so the durable asset is the pipeline that lets you re-measure.
- **Scope is bounded on purpose.** Better to implement three strategies with rigorous, honest evaluation than ten strategies shallowly. Non-goals (Sec. 8) are derived from this.
- **The messy parts get surfaced, not hidden.** Corpus-composition shortfalls, query-bucket disagreements, and any strategy that underperforms its reputation are reported explicitly. The friction is the narrative.

## 3. Corpus

### 3.1 Source

RAWG Video Games Database API. Free for personal/hobby use with attribution and an API key. Chosen over book datasets because (a) its terms cleanly permit free programmatic use with attribution -- we commit only game IDs + a fetch script, never redistributed text (Sec. 3.4) -- where most rich book corpora are academic-only Goodreads scrapes with murkier terms, and (b) gaming metadata has dense, specific jargon (studios, genres, mechanics, platforms) that makes the lexical-wins-on-rare-terms effect vivid.

### 3.2 Composition: stratified by era, quality-floored

The corpus is **balanced by construction across release eras**, not a representative sample of RAWG's catalog. This is a deliberate design choice to stress-test retrieval across vocabulary regimes (older titles use different terminology, have rarer names, and are underrepresented in embedding-model training data). **This is stated plainly because the corpus is intentionally non-representative; presenting a constructed corpus as a natural sample would be misleading.**

Sampling procedure:

1. **Strata:** release-era buckets -- `pre-2000`, `2000-2004`, `2005-2009`, `2010-2014`, `2015-2019`, `2020+`.
2. **Quality floors (applied to every candidate):**
   - Non-empty `description_raw` (RAWG's plain-text description field, not the HTML one).
   - Description length >= a minimum token threshold (exact value tuned during build; recorded in the run manifest).
   - English-language description (language-detected; non-English dropped).
   - Minimum ratings count >= a low floor -- high enough to exclude broken/abandoned/shovelware entries no one has ever rated, low enough to retain the long tail. This is a *junk filter*, not a popularity bias.
3. **Per-stratum sampling -- spread across popularity, not the popular head.** Sample N games per era bucket. *How* the N are drawn matters and is part of the methodology: naively taking RAWG's most-added (most popular) games per era produces a blockbusters-only corpus -- validated empirically during build, where a top-N-by-popularity draw gave a corpus whose *least* popular game still had ~80 ratings (Portal 2 / Skyrim at the head). That defeats the long-tail intent stated above and starves the rare-entity query bucket (Sec. 4.2) of obscure targets. Instead the sampler **stratifies each era's reachable result set across popularity magnitudes**: read RAWG's total `count` for the era's date range, divide the popularity-ranked list into **geometrically-spaced (log) bands** so each order of magnitude of popularity (the ~top-10, ~top-100, ~top-1,000, ~top-10,000) contributes roughly equally, and draw a seeded-random game from each band (bounded retries within a band when the drawn game fails the floors). Geometric (rather than linear) bands matter: popularity is a power law, so linear-by-rank sampling mirrors the catalog and yields a tail-dominated, mostly-obscure corpus; log bands give the *constructed* blockbuster-to-obscure balance this section calls for. This yields an even spread from blockbuster to obscure; the junk floor (item 2) still removes the dead tail, so all-junk deep bands under-fill naturally (item 4). Deterministic given the seed. (RAWG caps deep pagination at roughly its first ~10,000 results per query, so the *reachable* pool per era is the top ~10k by popularity -- still spanning blockbuster to genuinely obscure; the unreachable deep tail is near-zero-add junk the floor drops anyway. The window is configurable and recorded in the manifest.) Genre is **not** stratified; it is allowed to fall out naturally and is *reported* (histogram in README).
4. **Shortfall handling:** some strata (notably `pre-2000` with quality English descriptions) will under-fill. Documented fallback: redistribute the shortfall proportionally to adjacent eras, and report realized-vs-target distribution. The shortfall is expected and is part of the writeup, not a failure to hide.

Target corpus size: ~2,000-5,000 games. Sized to keep one-time CPU embedding in the minutes range and to keep manual relevance labeling (Sec. 4.2) tractable.

### 3.3 Indexed fields

Per game, the indexed document concatenates: `title`, `description_raw`, `genres`, `tags`, `developers`, `platforms`, `released` (date). The renderer that builds the indexed text from a record is a pure function (testable, deterministic), mirroring the recipe project's renderer pattern.

### 3.4 Provenance

The fetched corpus is pinned with a `fetched_at` timestamp, record count, the strata config used, and the realized distribution.

**RAWG content is not redistributed.** RAWG's [Terms of Service](https://rawg.io/terms) explicitly prohibit data redistribution ("you may use the data with your API access only for your projects"), so `description_raw` and other fetched text are **never** committed to the repo. What *is* committed is enough to reproduce the exact corpus: the sampled **game IDs**, the **run manifest** (`fetched_at`, strata config, realized-vs-target distribution, library/model versions, CPU specs), and **`fetch_corpus.py`**. A fresh clone materializes the corpus text into a **gitignored on-disk cache** via a one-time fetch with a free RAWG key (key in gitignored `.env`). This is a free-tier, attribution-with-hyperlink use (hobby/non-commercial), which the ToS permits; it is the *redistribution* of the text that is not. See Sec. 7 for how this splits the reproducibility story.

## 4. Evaluation

Two complementary evaluation tracks, mirroring the recipe project's "trustworthy baseline + story-telling custom set" split.

### 4.1 Correctness track -- established benchmark

Run the pipeline against **SciFact** (a standard BEIR dataset, ~5.2k docs / ~300 test queries) with its published relevance judgments. Purpose: **prove the implementation is correct** by hitting numbers in the neighborhood of published results. This validates that BM25, the embedding indexing, fusion, and reranking are implemented correctly before any conclusions are drawn from the custom corpus. If these numbers are wildly off published baselines, there is a bug, full stop.

SciFact was chosen because it is small enough to embed and evaluate on CPU in low single-digit minutes, has heavily-published baselines to check against (BM25 nDCG@10 ~ 0.62, SBERT ~ 0.53 -- a BM25-favorable set, so it also exercises the lexical-wins case), and is **publicly redistributable**, which keeps this track **fully keyless and zero-setup** -- the "clone and reproduce" proof. (Larger BEIR sets -- FiQA, TREC-COVID, MS MARCO -- are avoided here: slower CPU loops, no upside for a correctness check.) **NFCorpus** (~3.6k docs) is an optional stretch second sanity dataset.

SciFact's labels double as the **bake-off harness** (Sec. 5.1, Sec. 9): the embedding-model and reranker picks are selected on this real labeled data rather than chosen blind.

### 4.2 Story track -- custom bucketed query set

A hand-built query set over the game corpus, with relevance judgments authored by a single annotator (caveat noted, Sec. 8) on a **graded 0-2 scale** (`0` not relevant, `1` relevant, `2` highly relevant), against a short written rubric for consistency. Queries are bucketed by type, **designed to exercise the corpus strata**:

- **Exact-term / rare-entity** -- specific titles (incl. obscure pre-2000 ones), studio names, exact mechanics/jargon. Expected lexical-wins bucket.
- **Paraphrase** -- same intent as a title/description but reworded, no shared rare terms. Expected dense-wins bucket.
- **Conceptual / intent** -- "games like X but Y", thematic/vibe queries that should match across eras and may share *no* query terms with relevant docs. Expected dense-wins bucket; hardest for lexical.

The bucket design is the analytical heart. Reporting per-bucket, per-strategy metrics is what surfaces the "where each wins" story rather than a single aggregate number that hides the tradeoff.

**Judging protocol -- pooled and blind.** Relevance is *not* judged by eyeballing the corpus for each query (that finds mostly lexically-surfaceable docs and systematically under-credits dense retrieval on the paraphrase/conceptual buckets -- the very buckets it should win). Instead: run **all** strategies, pool the **union** of each strategy's top-*k* per query, present that pool to the annotator **without** revealing which strategy surfaced each doc, and judge the pool on the 0-2 scale. A query that ends with **zero relevant docs** in its pool is dropped with a warning, never silently scored zero (see Sec. 6). This pooled-and-blind protocol is the standard TREC approach and is what makes the "where each wins" comparison trustworthy.

### 4.3 Metrics

- **recall@k** (k in {5, 10, 20}) -- did we retrieve the relevant docs at all (first-stage health).
- **MRR** -- how high is the first relevant doc (precision-at-top proxy).
- **nDCG@10** -- graded, rank-aware overall quality. Gains use the custom set's 0-2 labels (Sec. 4.2); the BEIR/SciFact track uses that dataset's own qrels.

Per-bucket and per-stratum breakdowns in addition to aggregates. Results cached on disk so reruns are cheap (recipe project pattern).

### 4.4 Cost / latency track

For each strategy, measured on commodity CPU:

- **Index build time** (one-time) and **index memory footprint**.
- **Query latency**, reported as p50 and p95 over the full query set (not just mean -- tail latency is the production-relevant number). At this corpus scale brute-force vector search is sub-millisecond, so dense/hybrid query latency is dominated by query *encoding* cost -- which is why model choice (Sec. 5.1) moves this axis by ~10x.
- **Compute cost** expressed in wall-clock and, where an API model is used, **dollar cost** per 1k queries.

Absolute latency numbers are machine-dependent, so the **run manifest pins CPU model and core count**, and the analysis leans on **relative** cost between strategies on the same box rather than absolute milliseconds.

Output: a **quality-vs-cost Pareto frontier** across strategies, with the explicit observation of whether the nDCG-best strategy is Pareto-optimal once cost is included.

## 5. Architecture

Pipeline stages, each independently measurable (retrieve -> fuse -> rerank):

```
                +-------------+
   query ------>|   BM25      |--+
                +-------------+  |
                                 +--> RRF fusion --> top-K shortlist --> cross-encoder rerank --> ranked results
                +-------------+  |                                       (optional 2nd stage)
   query ------>|   Dense     |--+
                +-------------+
```

1. **BM25 retriever** -- lexical first-stage. CPU-only by nature. Library-backed (e.g. `bm25s` / `rank_bm25`).
2. **Dense retriever** -- neural embeddings + nearest-neighbor search. Embeddings computed once at index time. Brute-force or FAISS-flat search is fine at this corpus scale; ANN is a documented non-goal.
3. **RRF fusion** -- combines BM25 and dense *ranks* (not raw scores -- scores are incomparable across retrievers; ranks are not). ~15 lines.
4. **Cross-encoder reranker** -- second-stage precision layer over the fused top-K shortlist (K ~ 50). Default `cross-encoder/ms-marco-MiniLM-L-6-v2` (~22M params, ~2-5 ms/pair on CPU, so a 50-doc shortlist reranks in ~100-300 ms). Expensive per query-doc pair, which is exactly why it runs only on a shortlist. This is where the largest measured quality jump is expected, and the "broad cheap recall, then narrow expensive precision" structure is the point.

### 5.1 The model interface (key design decision)

All embedding models sit behind a single `EmbeddingModel` protocol so that local and API models are interchangeable by config, not by code change. Defined up front because retrofitting it later is painful (a lesson that transfers directly from production migration work). The core benchmark default is **`bge-small-en-v1.5`** (33M params, 384-dim) -- the CPU quality/cost sweet spot -- with **`all-MiniLM-L6-v2`** (22M) kept as a "runs anywhere" reproducibility floor and contrast point. The Sec. 9 bake-off selects the default on SciFact (nDCG@10 vs CPU encode time) over `{all-MiniLM-L6-v2, bge-small-en-v1.5, bge-base-en-v1.5, snowflake-arctic-embed-s, EmbeddingGemma-300M}`. **`EmbeddingGemma-300M`** is included deliberately as a *reported* heavier-local Pareto point: ~9x the params of bge-small, so ~10x the dense query latency (~150-250 ms vs ~20 ms) and ~1.2 GB resident -- likely higher quality *and* higher cost, which is exactly the kind of frontier data point the Sec. 4.4 Pareto analysis exists to surface. It is reported, not the default; the keyless core path stays fast. An **API** model (e.g. a hosted embedding endpoint) is an optional, documented extension that adds a dollar-cost axis; reproducing that slice requires a key and is fenced off so the core eval never depends on it.

The cross-encoder reranker sits behind a parallel `Reranker` protocol for the same reason. Default `cross-encoder/ms-marco-MiniLM-L-6-v2`; the bake-off compares it against `ms-marco-MiniLM-L-12-v2` (more quality, ~2x latency) and `bge-reranker-base`, with `bge-reranker-v2-m3` (278M) available as a fenced quality ceiling that is too slow for the CPU core path.

## 6. Error & edge-case handling

The governing principle (carried over from the recipe project): **silent, plausible-looking wrongness is the worst outcome; the harness must be able to detect and count it.**

| Case | Detection | Behavior |
|---|---|---|
| Corpus doc with empty/too-short description after fetch | Quality floor at fetch time | Excluded from corpus; counted in fetch manifest |
| Non-English description slips through detector | Spot-check + language confidence threshold | Excluded; rate reported |
| Strata under-fill | Realized vs. target count per bucket | Documented redistribution; both distributions reported |
| Embedding model silently grabs GPU and errors on old AMD card | Explicit `device="cpu"` + startup assertion | Forced CPU; fail loud if unavailable rather than silently slow |
| Query with zero relevant docs after judging | Pooled-union judgment yields no relevant grade (1 or 2) for the query (Sec. 4.2) | Query dropped from set with warning; never silently scored 0 |
| Relevance-judgment / corpus ID mismatch | Join-time key validation | Hard fail at load; never silently mis-scores (this is the analog of the recipe project's brotli mis-bucketing bug -- a class of bug that corrupts results invisibly, so it must fail loud) |
| BEIR correctness numbers far from published | Compare against published range | Treat as implementation bug, not a finding; block conclusions until resolved |
| Cross-encoder receives fewer than K candidates | Length check on shortlist | Rerank whatever exists; record short-shortlist rate |
| API model used without key | Key presence check at startup | Skip API slice with clear message; core eval proceeds unaffected |
| RAWG list page unavailable (cap or outage) | 404 (page past pagination cap) or 5xx surviving retries | Transient 5xx/timeouts get exponential-backoff retries (logged); a 404 or a persistent 5xx is treated as an empty page (cached so it is not re-fetched, band under-fills) so a long fetch never crashes on one bad page |

## 7. Reproducibility

Reproducibility splits into two tracks because of the RAWG redistribution constraint (Sec. 3.4):

- **Correctness track (SciFact): fully keyless, zero-setup.** CPU-only, no key, no GPU. `pip install` + one command. This is the "clone and reproduce" proof -- the publicly redistributable dataset is fetched by its standard loader.
- **Custom RAWG track: one-time free fetch, then keyless.** The repo commits sampled game IDs + manifest + `fetch_corpus.py`, not the text. A fresh clone runs `fetch_corpus.py` once with a free RAWG key (gitignored `.env`) to materialize the gitignored corpus cache; everything downstream is keyless and cached. Free RAWG key != paid API -- the "no *paid* key" principle holds.
- **API model comparison:** optional, fenced, requires a (paid) key; clearly labeled as non-essential.
- All eval results cached on disk; reruns cheap.
- **Run manifest records:** model versions, corpus `fetched_at`, strata config, realized-vs-target distribution, library versions, **CPU model + core count** (for honest latency framing, Sec. 4.4), and the dated sources for the model/dataset picks (Sec. 0).

## 8. Non-goals (derived from Sec. 2)

- **No fine-tuning** of embedding or cross-encoder models. Off-the-shelf only.
- **No approximate-nearest-neighbor index tuning.** Corpus is small enough for flat search; ANN (HNSW/IVF) parameter sweeps are explicitly out of scope, though the writeup notes what would change at larger scale (where the infra story lives).
- **No distributed / sharded index.** Single machine. Scaling discussion is prose, not code.
- **No query-expansion / HyDE / contextual-retrieval techniques.** Documented as a non-goal with the evidence that their benefit is mixed for precise queries; naming the tradeoff substitutes for building it.
- **No multimodal** (cover-art / screenshot retrieval). Text only.
- **No production serving layer.** This is a benchmark, not a service. (A serving layer would be a *separate* project -- and is a candidate for the next portfolio piece, playing to the infra background.)
- **Relevance judgments are single-annotator.** N is small and unreplicated; inter-annotator agreement is not measured. This caps the strength of the custom-track conclusions and is stated as a limitation, not papered over.

## 9. Open questions (to resolve during build)

1. Exact description-length and ratings-count floors -- tune empirically against realized corpus quality; record final values. *(Still open -- build-time tuning.)*
2. ~~Which BEIR dataset for the correctness track.~~ **Resolved (Sec. 0 / Sec. 4.1): SciFact**, NFCorpus optional stretch.
3. ~~Local embedding model choice.~~ **Resolved (Sec. 0 / Sec. 5.1): default `bge-small-en-v1.5`, floor `all-MiniLM-L6-v2`, `EmbeddingGemma-300M` reported.** The bake-off remains as an *execution* step -- confirm the default on SciFact over the named slate and record the realized nDCG@10/latency table; the reranker default (`ms-marco-MiniLM-L-6-v2`) is confirmed the same way against `L-12-v2` / `bge-reranker-base`.
4. Query-set size -- enough per bucket for the per-bucket numbers to be non-noisy, bounded by single-annotator labeling effort. *(Still open -- build-time.)*
5. BM25 library -- `bm25s` (faster) vs `rank_bm25`. *(Open -- decide in the implementation plan.)*
6. Whether the `barefeetinthekitchen`-style "obvious case scores surprisingly badly" pattern from the recipe project recurs here -- i.e., budget time to investigate any strategy/bucket cell that scores implausibly, since that's usually a scoring bug and occasionally a real finding.
