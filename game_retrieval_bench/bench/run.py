"""Orchestration CLIs for the story track (heavy: these load the real models).

Workflow:
  0. python -m game_retrieval_bench.bench.browse --html  -> data/cache/corpus_browser.html
                                                            (browse the corpus while authoring)
  1. Author queries into data/queries.json (intent-first; see docs/plan/grading-methodology.md).
  2. python -m game_retrieval_bench.bench.run pool      -> data/pools.json
  3. python -m game_retrieval_bench.bench.judging       -> data/qrels.json   (blind judging, HUMAN)
  4. python -m game_retrieval_bench.bench.run analyze   -> data/story_results.json + data/pareto.png

The library functions are unit-tested; this module is the thin wiring that runs them
over the real corpus and saves artifacts.
"""

from __future__ import annotations

import argparse
import json

from game_retrieval_bench.bench.corpus import corpus_eras, load_game_records, render_corpus
from game_retrieval_bench.bench.pooling import generate_pools
from game_retrieval_bench.bench.queryset import load_queryset
from game_retrieval_bench.bench.strategies import build_strategies
from game_retrieval_bench.config import DATA_DIR


def _write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def cmd_pool(args: argparse.Namespace) -> int:
    corpus = render_corpus(load_game_records())
    queryset = load_queryset(DATA_DIR / "queries.json")
    print(f"building strategies over {len(corpus)} docs (loads models)...", flush=True)
    strategies = build_strategies(corpus)
    print(f"pooling top-{args.k} per strategy for {len(queryset)} queries...", flush=True)
    pools = generate_pools(strategies, queryset, k=args.k)
    _write_json(DATA_DIR / "pools.json", pools)
    sizes = [len(v) for v in pools.values()] or [0]
    print(
        f"wrote data/pools.json: {len(pools)} queries, pool sizes "
        f"{min(sizes)}-{max(sizes)} (avg {sum(sizes) / len(sizes):.0f})"
    )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from game_retrieval_bench.bench.cost import latency_summary, measure_latency
    from game_retrieval_bench.bench.pareto import format_pareto_table, pareto_frontier, plot_pareto
    from game_retrieval_bench.bench.qrels import build_qrels
    from game_retrieval_bench.bench.storyeval import evaluate_story

    records = load_game_records()
    corpus = render_corpus(records)
    eras = corpus_eras(records)
    queryset = load_queryset(DATA_DIR / "queries.json")
    rows = json.loads((DATA_DIR / "qrels.json").read_text(encoding="utf-8"))
    qrels = build_qrels(rows, corpus)

    print("building strategies (loads models)...", flush=True)
    strategies = build_strategies(corpus)
    print(f"scoring story track over {len(qrels)} judged queries...", flush=True)
    story = evaluate_story(strategies, queryset, qrels, eras)

    query_texts = [q.text for q in queryset if q.query_id in qrels]
    cost: dict[str, dict[str, float]] = {}
    points = []
    for name, retriever in strategies.items():
        summary = latency_summary(measure_latency(retriever, query_texts, args.k))
        cost[name] = summary
        points.append(
            {"name": name, "quality": story[name]["overall"]["ndcg@10"], "cost": summary["p95"]}
        )

    frontier = pareto_frontier(points)
    _write_json(
        DATA_DIR / "story_results.json",
        {"story": story, "cost": cost, "pareto_frontier": [p["name"] for p in frontier]},
    )
    plot_pareto(points, frontier, DATA_DIR / "pareto.png")
    print("\n" + format_pareto_table(points, frontier))
    print("\nwrote data/story_results.json + data/pareto.png")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="story-track orchestration (heavy: loads models)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pool = sub.add_parser("pool", help="run all strategies and pool candidates -> data/pools.json")
    pool.add_argument("--k", type=int, default=20, help="top-k per strategy in the pool")
    pool.set_defaults(func=cmd_pool)
    analyze = sub.add_parser("analyze", help="score story track + cost + Pareto")
    analyze.add_argument("--k", type=int, default=20, help="latency-measurement retrieval depth")
    analyze.set_defaults(func=cmd_analyze)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
