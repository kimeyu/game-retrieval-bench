# Grading Methodology: Relevance Judgments for the Retrieval Benchmark

*Companion to the main design doc. Defines how query-game relevance is judged for the custom "story track" evaluation (design doc Sec. 4.2-4.3). Status: draft | Author: Michael Michalak*

---

## Purpose

The custom story-track eval depends on single-annotator relevance judgments over the RAWG game corpus. For single-annotator judgments to be **credible rather than idiosyncratic**, the grading must be rule-governed: a written rubric, applied consistently, recorded in an auditable format, produced through a workflow that guards against bias. This document specifies that process. Its credibility claim is modest and explicit -- "one annotator applied a clear, published rubric and reported their own self-consistency" -- not "these labels are ground truth."

## 1. Relevance scale: coarse 0 / 1 / 2

Judgments use a three-level graded scale. Three levels (not four or five) is a deliberate compromise: enough grading for nDCG to be non-degenerate, coarse enough for a single annotator to apply repeatably. Finer scales (0-3, 0-4) introduce more inter-judgment noise than a solo annotator can average out.

| Grade | Meaning | Rule of thumb |
|---|---|---|
| **2 -- highly relevant** | A central, obvious answer to the query. A knowledgeable user handed this game would say "yes, exactly." | Satisfies the full intent of the query. For multi-axis queries, satisfies *all* axes. |
| **1 -- partially relevant** | A reasonable but non-central answer. Satisfies some of the query intent, or is adjacent. | For a multi-axis query (e.g. "roguelike deckbuilder"), satisfies *one* axis but not all. For a constrained query ("like Hades but co-op"), matches the base vibe but violates the constraint. |
| **0 -- not relevant** | Does not satisfy the query intent in a way a user would accept. | Fails the core intent, or matches only incidental terms. |

**Workhorse rule for multi-axis / conceptual queries:** satisfies all axes -> 2; satisfies one axis -> 1; satisfies none -> 0. State this explicitly when grading so conceptual queries grade consistently.

**Worked examples:**

- Query `"Hades"` (exact-term): the game *Hades* -> 2; a direct sequel/remaster -> 1; an unrelated action game -> 0.
- Query `"roguelike deckbuilder"` (conceptual, two axes): a roguelike deckbuilder -> 2; a roguelike that is not a deckbuilder, or a deckbuilder that is not a roguelike -> 1; neither -> 0.
- Query `"games like Hades but co-op"` (constrained): a co-op action-roguelike -> 2; *Hades* itself (right vibe, fails the co-op constraint) -> 1; an unrelated co-op game -> 0.

## 2. Judgments are based on indexed metadata first

Grade each game against the **same fields the retrievers saw** (`title`, `description_raw`, `genres`, `tags`, `developers`, `platforms`, `released`). Where personal knowledge of a game supplements the metadata, that's allowed, but the primary basis is the available metadata -- it's what's fair to the retrievers and what keeps judgments reproducible by someone who doesn't know the game.

## 3. Workflow (the order matters)

The workflow is designed to prevent two specific failure modes: **circular queries** (authoring a query by looking at a game, baking in the answer) and **strategy-biased grading** (unconsciously rewarding the strategy you expect to win).

1. **Author queries intent-first.** Write each query from a *user intent* ("someone who wants a cozy farming sim with relationship mechanics"), not by looking at a target game. Commit the query set **before** running any retrieval. (Direct analog of the main design doc's "label before tuning the extractor" principle.)

2. **Design the relevant-set shape per query deliberately** (see Sec. 4) -- decide, at authoring time, whether a query is single-target or intended to have multiple graded matches.

3. **Pool candidates.** Run all retrieval strategies; take the **union of each strategy's top-K** results per query as the judging pool. Everything outside the pool is assumed grade 0. This is TREC-style pooling -- it makes grading tractable (~30-60 games/query instead of thousands).

4. **Grade the pool blind to strategy.** Present the pooled games in randomized order with **no indication of which strategy retrieved each**. Assign 0/1/2 per the rubric. *Then* join judgments back to strategy provenance for scoring. Blinding is what lets you honestly claim the comparison isn't tilted toward a favored strategy.

5. **Record judgments in a committed `qrels` file** -- `(query_id, game_id, grade)` rows, version-controlled, pinned like the rest of the corpus provenance. Standard IR format; makes labels auditable and metrics recomputable by anyone.

6. **Self-consistency re-grade.** A day later, re-grade a small random sample (~20 judgments) blind to the original grades, and report the self-agreement rate (e.g. "agreed with myself on 18/20"). This is the reliability proxy that directly answers "why should I trust these labels."

## 4. Query design and its effect on nDCG (joint decision)

Graded relevance only adds signal when a query has **multiple relevant games at different grades**. This must be designed in at authoring time, and it splits by bucket:

- **Exact-term / rare-entity queries** are typically **single-target** -- one obvious 2, perhaps a couple of 1s (sequels/remasters). On these, nDCG predictably collapses toward MRR. That's expected and fine; these queries exist to demonstrate the lexical-vs-dense contrast, not to exercise grading.
- **Conceptual / paraphrase queries** are deliberately authored to have **multiple graded matches** -- a few clear 2s and several 1s (e.g. "cozy farming sim with relationship mechanics" -> Stardew-likes as 2s, farming sims lacking the social angle as 1s). These are where nDCG@10 earns its place.

**Reporting consequence:** nDCG is meaningful specifically on the conceptual/paraphrase buckets; on the single-target exact-term bucket it tracks MRR and is reported as such. State this explicitly rather than presenting one aggregate nDCG that hides the distinction. If, in the end, the query set skews heavily single-target, the honest move is to demote or drop nDCG rather than present a degenerate metric as if it were informative.

## 5. Known limitations (stated, not hidden)

- **Pooling can miss relevant games no strategy retrieved**, slightly inflating everyone's recall. Well-understood TREC-pooling caveat; accepted at portfolio scale.
- **Single-annotator, fuzzy boundaries.** 0/1/2 boundaries (especially 1-vs-2) are not perfectly repeatable. Mitigations: written rubric, grading in one focused sitting to reduce drift, and the Sec. 3.6 self-consistency report as a rough reliability proxy. No inter-annotator agreement is measured.
- **Metadata-based judgment** means a game whose RAWG description is thin may be under-graded relative to its true relevance. This is fair to the retrievers (they saw the same thin text) but is a corpus-quality dependency worth noting.

## 6. Integration note for the build session

Most of this document is methodology that sits **on top of** whatever eval architecture already exists -- the rubric, intent-first authoring, blind grading, and self-consistency check impose no particular code structure.

The parts that **touch code and must be reconciled with existing work** are:

- **The `qrels` file format** -- `(query_id, game_id, grade)`. The Phase 2 eval harness consumes a nested `dict[query_id, dict[doc_id, int]]`; store the committed file as flat rows and adapt to the nested form on load (Phase 3 plan Task 5).
- **The pooling harness** -- union of per-strategy top-K, with a blind/randomized presentation order for grading and a *separate* join-back step to attach strategy provenance after grades are assigned. This is the main new harness component (Phase 3 plan Task 3-4).

Everything else can be layered in without disturbing existing architecture.
