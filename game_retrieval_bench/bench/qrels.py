from __future__ import annotations

from collections.abc import Callable

from game_retrieval_bench.eval.datasets import validate_qrels_against_corpus


def to_harness_qrels(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Flat (query_id, game_id, grade) judgment rows -> the nested
    {query_id: {game_id: grade}} the Phase 2 eval harness consumes."""
    nested: dict[str, dict[str, int]] = {}
    for row in rows:
        nested.setdefault(row["query_id"], {})[row["game_id"]] = int(row["grade"])
    return nested


def drop_unjudged_queries(
    qrels: dict[str, dict[str, int]],
    output_fn: Callable[[str], None] = print,
) -> dict[str, dict[str, int]]:
    """Drop queries with no positive (1/2) judgment so they are never silently scored 0
    (design Sec 6 zero-relevant rule); warn for each."""
    kept: dict[str, dict[str, int]] = {}
    for query_id, judged in qrels.items():
        if any(grade > 0 for grade in judged.values()):
            kept[query_id] = judged
        else:
            output_fn(f"[drop] query {query_id}: no positive judgment, excluded from scoring")
    return kept


def build_qrels(
    rows: list[dict],
    corpus: dict[str, str],
    output_fn: Callable[[str], None] = print,
) -> dict[str, dict[str, int]]:
    """Flat rows -> validated, scoring-ready nested qrels. Hard-fails if any judged
    game_id is not in the corpus (Sec 6, reusing the Phase 2 join validation)."""
    qrels = to_harness_qrels(rows)
    validate_qrels_against_corpus(corpus, qrels)
    return drop_unjudged_queries(qrels, output_fn)
