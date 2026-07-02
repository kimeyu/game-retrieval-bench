from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

from game_retrieval_bench.bench.queryset import Query

_RUBRIC = "Rubric: 0 = not relevant, 1 = partially relevant, 2 = highly relevant"


def _force_utf8_stdout(stream=None) -> None:
    """Make stdout UTF-8 with replacement so printing the rendered docs -- which carry
    RAWG's non-ASCII text (emoji, accents, CJK) -- cannot crash the judging session on a
    legacy console (e.g. Windows cp1252). No-op if the stream cannot be reconfigured."""
    stream = sys.stdout if stream is None else stream
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")


def _prompt_grade(input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> int:
    while True:
        raw = input_fn("grade (0/1/2): ").strip()
        if raw in ("0", "1", "2"):
            return int(raw)
        output_fn("please enter 0, 1, or 2")


def judge_query(
    query: Query,
    candidate_ids: list[str],
    corpus: dict[str, str],
    rng: random.Random,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> dict[str, int]:
    """Present the pool BLIND -- shuffled, no strategy/rank shown, each candidate as the
    full rendered indexed doc -- and collect a 0/1/2 grade per candidate."""
    shuffled = list(candidate_ids)
    rng.shuffle(shuffled)
    output_fn("")
    output_fn("")
    output_fn(f"=== QUERY [{query.bucket}]: {query.text} ===")
    output_fn(_RUBRIC)
    grades: dict[str, int] = {}
    for position, game_id in enumerate(shuffled, start=1):
        # Restate the query with every candidate (the exact phrasing matters when judging),
        # with a blank line between candidates for readability.
        output_fn("")
        output_fn(f"--- candidate {position}/{len(shuffled)} | QUERY: {query.text} ---")
        output_fn(corpus[game_id])
        grades[game_id] = _prompt_grade(input_fn, output_fn)
    return grades


def _load_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def run_judging(
    queryset: list[Query],
    pools: dict[str, list[str]],
    corpus: dict[str, str],
    qrels_path: Path | str,
    seed: int = 0,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> list[dict]:
    """Judge each not-yet-judged query, saving flat (query_id, game_id, grade) rows after
    each query so the session is resumable."""
    qrels_path = Path(qrels_path)
    rows = _load_rows(qrels_path)
    judged = {row["query_id"] for row in rows}
    rng = random.Random(seed)
    for query in queryset:
        if query.query_id in judged:
            output_fn(f"[skip] {query.query_id} already judged")
            continue
        grades = judge_query(query, pools[query.query_id], corpus, rng, input_fn, output_fn)
        rows.extend(
            {"query_id": query.query_id, "game_id": game_id, "grade": grade}
            for game_id, grade in grades.items()
        )
        _save_rows(qrels_path, rows)
        output_fn(f"[saved] {query.query_id}: {len(grades)} judgments")
    return rows


def recheck(
    rows: list[dict],
    queryset: list[Query],
    corpus: dict[str, str],
    sample_size: int,
    seed: int,
    re_grade: Callable[[Query, str], int],
) -> list[dict]:
    """Self-consistency proxy: re-grade a random sample BLIND to the original grade.
    Returns one dict per sampled pair -- {query_id, game_id, original, new} -- so the
    caller can measure not just agreement but the SHAPE of disagreement (see
    summarize_recheck). re_grade(query, doc_text) -> 0/1/2."""
    by_id = {q.query_id: q for q in queryset}
    rng = random.Random(seed)
    sample = rng.sample(rows, min(sample_size, len(rows)))
    return [
        {
            "query_id": row["query_id"],
            "game_id": row["game_id"],
            "original": row["grade"],
            "new": re_grade(by_id[row["query_id"]], corpus[row["game_id"]]),
        }
        for row in sample
    ]


def summarize_recheck(results: list[dict]) -> dict:
    """Agreement plus the shape of disagreement. adjacent = 1-grade flips (the fuzzy
    1-vs-2 / 1-vs-0 boundary, expected); swings = 2-grade flips (0<->2, the real
    inconsistencies worth reviewing) -- returned in full so the caller can list them."""
    agree = sum(1 for r in results if r["original"] == r["new"])
    adjacent = sum(1 for r in results if abs(r["original"] - r["new"]) == 1)
    swings = [r for r in results if abs(r["original"] - r["new"]) == 2]
    return {"agree": agree, "total": len(results), "adjacent": adjacent, "swings": swings}


def main(argv: list[str] | None = None) -> int:
    import argparse

    _force_utf8_stdout()  # judging prints non-ASCII doc text; do not let the console crash it

    from game_retrieval_bench.bench.corpus import load_game_records, render_corpus
    from game_retrieval_bench.bench.queryset import load_queryset
    from game_retrieval_bench.config import DATA_DIR

    parser = argparse.ArgumentParser(description="Blind judging CLI for the story track")
    parser.add_argument("--recheck", action="store_true", help="self-consistency re-grade pass")
    parser.add_argument("--sample", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    records = load_game_records()
    corpus = render_corpus(records)
    queryset = load_queryset(DATA_DIR / "queries.json")
    qrels_path = DATA_DIR / "qrels.json"

    if args.recheck:
        rows = _load_rows(qrels_path)
        titles = {doc_id: rec.title for doc_id, rec in records.items()}
        by_id = {q.query_id: q for q in queryset}

        def cli_regrade(query: Query, doc: str) -> int:
            print(f"=== RE-GRADE [{query.bucket}]: {query.text} ===")
            print(_RUBRIC)
            print(doc)
            return _prompt_grade(input, print)

        results = recheck(rows, queryset, corpus, args.sample, args.seed, cli_regrade)
        summary = summarize_recheck(results)
        print(f"\nself-consistency: agreed with original on {summary['agree']}/{summary['total']}")
        print(
            f"  disagreements: {summary['adjacent']} adjacent (1-step), "
            f"{len(summary['swings'])} two-grade swing(s) (0<->2)"
        )
        for r in summary["swings"]:
            q = by_id[r["query_id"]]
            title = titles.get(r["game_id"], r["game_id"])
            print(f"    swing [{r['query_id']}] {r['original']} -> {r['new']}  {title}  | {q.text}")
        artifact = {
            "agree": summary["agree"],
            "total": summary["total"],
            "adjacent": summary["adjacent"],
            "swings": len(summary["swings"]),
            "sample": results,
        }
        (DATA_DIR / "recheck.json").write_text(
            json.dumps(artifact, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {DATA_DIR / 'recheck.json'}")
    else:
        pools = json.loads((DATA_DIR / "pools.json").read_text(encoding="utf-8"))
        run_judging(queryset, pools, corpus, qrels_path, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
