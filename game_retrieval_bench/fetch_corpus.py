from __future__ import annotations

import random
import sys
from datetime import UTC, datetime
from typing import Any

from game_retrieval_bench.config import (
    CORPUS_CACHE_PATH,
    CORPUS_IDS_PATH,
    ERA_BUCKETS,
    MANIFEST_PATH,
    RAWG_DETAIL_CACHE_DIR,
    QualityFloors,
    StrataConfig,
    era_date_range,
)
from game_retrieval_bench.corpus.manifest import build_manifest, write_manifest
from game_retrieval_bench.corpus.store import (
    DetailCache,
    write_corpus_cache,
    write_corpus_ids,
)
from game_retrieval_bench.rawg.client import RawgClient
from game_retrieval_bench.rawg.filters import EXCLUSION_REASONS, detect_language, evaluate_floors
from game_retrieval_bench.rawg.models import GameRecord, parse_game
from game_retrieval_bench.rawg.sampling import sample_corpus, stratify


def gather_candidates(
    client: Any,
    config: StrataConfig,
    floors: QualityFloors,
    detect_language=detect_language,
) -> tuple[dict[str, list[GameRecord]], dict[str, int], int]:
    by_era: dict[str, list[GameRecord]] = {label: [] for label, _, _ in ERA_BUCKETS}
    excluded = {reason: 0 for reason in EXCLUSION_REASONS}
    fetched_count = 0
    target = int(config.per_stratum_quota * config.candidate_buffer)

    for label, lo, hi in ERA_BUCKETS:
        dates = era_date_range(lo, hi)
        for item in client.list_games(
            dates=dates, ordering="-added", max_pages=config.max_pages_per_era
        ):
            if int(item.get("ratings_count") or 0) < floors.min_ratings_count:
                excluded["low_ratings"] += 1
                continue
            detail = client.get_game(item["id"])
            fetched_count += 1
            record = parse_game(detail)
            result = evaluate_floors(record, floors, detect_language)
            if result.passed:
                by_era[label].append(record)
            else:
                excluded[result.reason] += 1
            if len(by_era[label]) >= target:
                break
    return by_era, excluded, fetched_count


def build_corpus(
    client: Any,
    config: StrataConfig,
    floors: QualityFloors,
    detect_language=detect_language,
    fetched_at: str | None = None,
) -> tuple[list[GameRecord], dict[str, Any]]:
    by_era, excluded, fetched_count = gather_candidates(client, config, floors, detect_language)
    all_candidates = [record for records in by_era.values() for record in records]
    buckets = stratify(all_candidates)
    result = sample_corpus(buckets, config, random.Random(config.seed))
    manifest = build_manifest(
        fetched_at=fetched_at or datetime.now(UTC).isoformat(),
        sample_result=result,
        floors=floors,
        config=config,
        fetched_count=fetched_count,
        excluded_counts=excluded,
    )
    return list(result.selected), manifest


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    import os

    api_key = os.environ.get("RAWG_API_KEY")
    if not api_key:
        print(
            "ERROR: RAWG_API_KEY not set. Copy .env.example to .env and add a free "
            "key from https://rawg.io/apidocs",
            file=sys.stderr,
        )
        return 2

    config = StrataConfig()
    floors = QualityFloors()
    client = RawgClient(api_key, cache=DetailCache(RAWG_DETAIL_CACHE_DIR))

    records, manifest = build_corpus(client, config, floors)

    write_corpus_cache(CORPUS_CACHE_PATH, records)
    write_corpus_ids(CORPUS_IDS_PATH, [record.id for record in records])
    write_manifest(MANIFEST_PATH, manifest)

    print(f"Corpus size: {manifest['corpus_size']}")
    for label, _, _ in ERA_BUCKETS:
        dist = manifest["realized_distribution"][label]
        print(f"  {label:10s} realized={dist['realized']:5d} target={dist['target']:5d}")
    print(f"Excluded: {manifest['excluded_counts_by_reason']}")
    print(f"Wrote {CORPUS_IDS_PATH} and {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
