# game-retrieval-bench

A CPU-only benchmark that asks a cost-aware question about retrieval: **when is the cheap
strategy good enough, and when is the expensive one worth it?** It compares four retrieval
strategies -- BM25 (lexical), dense embeddings, RRF hybrid, and cross-encoder reranking --
on a custom video-game corpus, and reports quality per query type against measured cost.

> **Part of a three-project portfolio on cost-aware AI engineering:** [recipe-extract-skill](https://github.com/kimeyu/recipe-extract-skill) → **game-retrieval-bench** → [retrieval-cost-bench](https://github.com/kimeyu/retrieval-cost-bench)

The contribution is the *evaluation*, not the retriever code (thousands of those exist): a
bucketed query set authored intent-first, blind graded relevance judgments with a published
rubric and a self-consistency check, per-query-type results, and a quality-vs-cost Pareto
analysis. Everything runs on commodity CPU -- no GPU, no paid API.

Second project in a portfolio on cost-aware AI engineering ([project 1](https://github.com/kimeyu/recipe-extract-skill) used a deterministic
parser before reaching for an LLM; this one uses lexical retrieval before dense, and
measures when each wins).

## Headline findings

Measured on a 2,352-game RAWG corpus with 62 hand-judged queries across three query types.
Quality is graded nDCG@10 (higher is better).

**1. In-domain, lexical BM25 beats dense embeddings -- the opposite of the academic result.**
On the standard SciFact benchmark, dense (bge-small) beats BM25 (0.722 vs 0.662). On this
game corpus, BM25 wins every bucket:

| strategy | exact-term | paraphrase | conceptual | overall |
|---|---|---|---|---|
| bm25 | **0.938** | 0.526 | 0.471 | 0.638 |
| dense | 0.865 | 0.482 | 0.402 | 0.576 |
| fused (RRF hybrid) | 0.907 | 0.562 | 0.548 | 0.668 |
| reranked (hybrid + rerank) | **0.956** | **0.577** | **0.573** | **0.698** |

Why: the indexed documents are keyword-rich structured metadata (title, genres, tags,
developer), so BM25 has strong lexical signal to match -- unlike SciFact's free-text
scientific claims. The expensive embedding model is not automatically the better choice; the
corpus decides. (nDCG on exact-term is near-degenerate -- those queries have one right
answer, so it tracks MRR, and BM25's exact-term MRR is 1.000: it puts the named title at
rank 1 every time. nDCG carries real signal on the multi-graded paraphrase and conceptual
buckets.)

**2. A reranker that HURT out-of-domain HELPS in-domain -- same model.** The cheap
`ms-marco-MiniLM-L-6-v2` cross-encoder *reduced* quality on SciFact (0.691 vs 0.714 for the
un-reranked hybrid). On games it *improves* it (0.698 vs 0.668) and is the top strategy in
every bucket. Reranking's value is domain-dependent, not a universal win -- an honest "it
depends," backed by the same code producing both results.

**3. Hybrid helps overall but dilutes strong lexical signal.** RRF fusion beats both BM25 and
dense overall (0.668), but on exact-term it slips below BM25 alone (0.907 vs 0.938) --
blending in the weaker dense ranking costs a little where BM25 was already near-perfect.

**4. Cost changes the recommendation.** Per-query p95 latency spans four orders of magnitude:

| strategy | nDCG@10 | p95 latency | Pareto frontier |
|---|---|---|---|
| bm25 | 0.638 | 0.3 ms | yes (cheapest) |
| dense | 0.576 | 19 ms | no (dominated) |
| fused | 0.668 | 19 ms | yes |
| reranked | 0.698 | 2041 ms | yes (best quality) |

BM25 delivers 91% of the best strategy's nDCG (0.638 vs 0.698) at 0.3 ms versus 2041 ms --
roughly four orders of magnitude cheaper. Dense alone is off the frontier entirely: fused
matches its latency with markedly higher quality. Reranking buys the top +0.03 nDCG over
fused at ~100x the latency -- worth it only under a loose latency budget. Latency is
hardware-specific (measured single-threaded on a 16-core Intel CPU); the *shape* -- the
relative ordering and the reranker cost cliff -- is the portable finding.

![Quality vs cost, Pareto frontier marked](data/pareto.png)

## Correctness anchor: validated on SciFact first

Before trusting any number on my own corpus, the same retrieval code is validated against
**SciFact** (a public BEIR benchmark with known-good published numbers). This is a
verify-then-explore structure: prove the machinery on a public dataset, then apply it to a
domain I designed.

| | BM25 | dense (bge-small) | reranker vs hybrid |
|---|---|---|---|
| SciFact (public) | 0.662 | **0.722** | hurts (0.691 vs 0.714) |
| Games (this repo) | **0.638** | 0.576 | helps (0.698 vs 0.668) |

The same code reproduces the expected SciFact ordering (dense > BM25, matching published
results), which is what makes the flipped in-domain result believable rather than an
implementation bug. The SciFact path needs no API key (see Reproduce), so the machinery is
independently checkable even by someone who never fetches the game corpus. Full bake-off
across embedding and reranker models: `data/bakeoff_results.txt`.

## Why trust the labels

Single-annotator relevance judgments are only credible if they are rule-governed. Full rubric
and workflow: `docs/plan/grading-methodology.md`. In short:

- **Intent-first, bucketed queries.** 62 queries authored from user intent (not by looking at
  a target game), in three types: *exact-term* (specific titles/studios), *paraphrase* (one
  game described in other words), *conceptual* (a category or "like X but Y"). The query set
  was committed before any retrieval was run.
- **TREC-style pooling.** For each query, the union of every strategy's top-20 is the judging
  pool (~30-46 candidates); everything outside is grade 0. This keeps judging tractable and
  fair to every strategy.
- **Blind, graded 0/1/2 judging.** Candidates are shown shuffled, with no strategy or rank
  revealed, as the full indexed document -- the same text the retriever saw. Grades are
  assigned, then joined back to strategy provenance for scoring.
- **Self-consistency check.** A 40-item random sample was re-graded blind a second time:
  **34/40 (85%) agreement, all 6 disagreements one-grade boundary flips (fuzzy 1-vs-2 /
  1-vs-0), zero two-grade swings.** Judgments and the recheck sample are committed
  (`data/qrels.json`, `data/recheck.json`).

The credibility claim is modest and explicit: one annotator applied a published rubric,
blind, and reported measured self-consistency -- not "ground truth."

## Reproduce

```
pip install -e ".[dev]"
```

**Verify the machinery (SciFact, no key, one command).** Downloads SciFact via `ir-datasets`
and checks BM25 lands in its published nDCG band:

```
pytest -m slow
```

**Reproduce the games findings (free RAWG key).** RAWG data cannot be redistributed, so the
corpus is fetched locally with your own free key:

```
cp .env.example .env                                 # add a free key: https://rawg.io/apidocs
python -m game_retrieval_bench.fetch_corpus          # materialize the 2,352-game corpus
python -m game_retrieval_bench.bench.run pool        # pool candidates (loads models)
python -m game_retrieval_bench.bench.judging         # blind-judge the pool (or reuse committed qrels)
python -m game_retrieval_bench.bench.run analyze     # per-bucket metrics + cost + Pareto
```

Heavy steps embed the corpus on CPU (a few minutes); run them in the background. The
committed `data/queries.json`, `data/qrels.json`, and `data/story_results.json` let you
inspect every finding without a key -- only re-running from scratch needs one. A corpus
browser (`python -m game_retrieval_bench.bench.browse --html`) generates a self-contained
HTML page for exploring the corpus while authoring queries.

## The corpus

2,352 games sampled from RAWG, **log-stratified across popularity** so it spans obscure
5-rating titles up to blockbusters (a naive top-N sample is all blockbusters; a uniform
sample is all obscurities). Also **era-stratified** across six release-year bands (pre-2000
through 2020+). Quality floors: >= 20 description words, >= 5 ratings, English. Each game is
rendered into one indexed document (title, description, genres, tags, developers, platforms,
release) -- the same text the retriever indexes and the annotator grades. Composition and
provenance: `data/manifest.json`.

## Data and licensing

Game data is from the [RAWG Video Games Database API](https://rawg.io/). RAWG prohibits
redistributing its game text, so this repo commits **only** game IDs, a corpus manifest, a
fetch script, and my own queries, judgments, and results -- never RAWG description text. A
free key reconstructs the corpus locally. The SciFact correctness track needs no key.
Released under the MIT License.

## What this is not

- **Not ground truth.** Single annotator, ~85% self-consistency; the 0/1/2 boundaries are
  genuinely fuzzy.
- **Not a large study.** 62 queries; findings are directional, reported per-bucket with
  counts, not as significance tests.
- **Pooling can miss relevant games** no strategy retrieved, slightly inflating everyone's
  recall equally (a known TREC-pooling caveat).
- **The paraphrase bucket kept lexical overlap.** "Reworded" queries still shared vocabulary
  with the keyword-rich documents, so BM25 kept traction -- this bucket did not fully isolate
  a pure semantic-gap case. That is itself a finding about how hard true lexical divorce is on
  metadata-style corpora.
- **Latency is hardware-specific.** The relative ordering and the reranker cost cliff are
  portable; the absolute milliseconds are not.
- **Not a service, not tuned.** No fine-tuning, no ANN index tuning, text fields only,
  CPU-only by design. Serving-time behavior under load is [a separate companion project](https://github.com/kimeyu/retrieval-cost-bench).

## Layout

- `game_retrieval_bench/retrieval/` -- the four strategies and a CPU device guard (fails loud
  if a non-CPU device is requested)
- `game_retrieval_bench/eval/` -- SciFact correctness track + graded-metrics harness
- `game_retrieval_bench/bench/` -- the story track: corpus bridge, query set, pooling,
  blind judging, scoring, cost, Pareto
- `docs/plan/retrieval-bench-design.md` -- full design and resolved decisions
- `docs/plan/grading-methodology.md` -- the relevance-judgment rubric and workflow
- `data/` -- committed IDs, manifest, query set, judgments, results (no RAWG text)

Defaults: embeddings `BAAI/bge-small-en-v1.5`, reranker
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Python 3.11+.
