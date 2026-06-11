from __future__ import annotations

import random
import sys
import time
from collections.abc import Callable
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

# Heartbeat: emit a progress message every this many detail fetches within an era.
PROGRESS_INTERVAL = 25


def gather_candidates(
    client: Any,
    config: StrataConfig,
    floors: QualityFloors,
    detect_language=detect_language,
    on_progress: Callable[[str], None] | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, list[GameRecord]], dict[str, int], int]:
    """Sample candidates per era, spread across the popularity distribution.

    For each era, read RAWG's total result count, divide the popularity-ranked list
    into ``target`` bands, and draw a seeded-random game from each band (bounded
    retries when the draw fails the floors). This avoids the popular-head bias of a
    plain top-N draw and lets deep all-junk bands under-fill naturally.
    """
    if rng is None:
        rng = random.Random(config.seed)
    page_size = 40
    by_era: dict[str, list[GameRecord]] = {label: [] for label, _, _ in ERA_BUCKETS}
    excluded = {reason: 0 for reason in EXCLUSION_REASONS}
    fetched_count = 0
    target = int(config.per_stratum_quota * config.candidate_buffer)

    def report(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    for label, lo, hi in ERA_BUCKETS:
        dates = era_date_range(lo, hi)
        count = client.count_games(dates=dates, page_size=page_size)
        # RAWG caps deep pagination (~max_result_window results), so only the top
        # slice by popularity is reachable; stratify within that window.
        reachable = min(count, config.max_result_window)
        report(f"[{label}] {count} games ({reachable} reachable); sampling toward {target}...")
        if reachable <= 0:
            report(f"[{label}] done: kept 0 (no games)")
            continue
        seen_ids: set[int] = set()
        # Log-stratified bands: geometric edges over ranks 1..reachable so each order of
        # magnitude of popularity contributes roughly equally (a blockbuster-to-obscure
        # balance, not a tail-dominated mirror of the catalog's power-law shape).
        for band in range(target):
            band_lo = int(reachable ** (band / target))
            band_hi = min(max(int(reachable ** ((band + 1) / target)), band_lo + 1), reachable + 1)
            for _attempt in range(config.max_tries_per_band):
                if band_lo >= band_hi:
                    break
                rank = rng.randrange(band_lo, band_hi)  # 1-based popularity rank
                page = (rank - 1) // page_size + 1
                items = client.get_list_page(dates=dates, page=page, page_size=page_size)
                offset = (rank - 1) % page_size
                if offset >= len(items):
                    continue
                item = items[offset]
                game_id = item.get("id")
                if game_id in seen_ids:
                    continue
                seen_ids.add(game_id)
                if int(item.get("ratings_count") or 0) < floors.min_ratings_count:
                    excluded["low_ratings"] += 1
                    continue
                detail = client.get_game(game_id)
                fetched_count += 1
                record = parse_game(detail)
                result = evaluate_floors(record, floors, detect_language)
                if result.passed:
                    by_era[label].append(record)
                    break
                excluded[result.reason] += 1
            if (band + 1) % PROGRESS_INTERVAL == 0:
                report(f"[{label}] band {band + 1}/{target}, kept {len(by_era[label])}")
        report(f"[{label}] done: kept {len(by_era[label])}")
    return by_era, excluded, fetched_count


def build_corpus(
    client: Any,
    config: StrataConfig,
    floors: QualityFloors,
    detect_language=detect_language,
    fetched_at: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[list[GameRecord], dict[str, Any]]:
    by_era, excluded, fetched_count = gather_candidates(
        client, config, floors, detect_language, on_progress, rng=random.Random(config.seed)
    )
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

    start = time.monotonic()

    def progress(message: str) -> None:
        print(f"[{time.monotonic() - start:6.1f}s] {message}", flush=True)

    print("Fetching corpus from RAWG (cached details are reused)...", flush=True)
    records, manifest = build_corpus(client, config, floors, on_progress=progress)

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
