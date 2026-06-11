from __future__ import annotations

import random
from dataclasses import dataclass

from game_retrieval_bench.config import ERA_BUCKETS, StrataConfig, era_for_year, released_year
from game_retrieval_bench.rawg.models import GameRecord


@dataclass(frozen=True)
class SampleResult:
    selected: tuple[GameRecord, ...]
    target_per_stratum: int
    realized: dict[str, int]
    available: dict[str, int]


def stratify(records: list[GameRecord]) -> dict[str, list[GameRecord]]:
    buckets: dict[str, list[GameRecord]] = {label: [] for label, _, _ in ERA_BUCKETS}
    for record in records:
        label = era_for_year(released_year(record.released))
        if label is not None:
            buckets[label].append(record)
    return buckets


def sample_corpus(
    buckets: dict[str, list[GameRecord]],
    config: StrataConfig,
    rng: random.Random,
) -> SampleResult:
    labels = [label for label, _, _ in ERA_BUCKETS]
    index = {label: i for i, label in enumerate(labels)}
    quota = config.per_stratum_quota

    shuffled: dict[str, list[GameRecord]] = {}
    for label in labels:
        items = list(buckets.get(label, []))
        rng.shuffle(items)
        shuffled[label] = items

    selected: dict[str, list[GameRecord]] = {label: shuffled[label][:quota] for label in labels}
    leftovers: dict[str, list[GameRecord]] = {label: shuffled[label][quota:] for label in labels}

    target_total = quota * len(labels)
    deficit = target_total - sum(len(v) for v in selected.values())

    if deficit > 0:
        underfilled = [label for label in labels if len(selected[label]) < quota]

        def nearest_distance(label: str) -> int:
            if not underfilled:
                return 0
            return min(abs(index[label] - index[u]) for u in underfilled)

        pool: list[tuple[int, int, GameRecord]] = []
        for label in labels:
            for record in leftovers[label]:
                pool.append((nearest_distance(label), index[label], record))
        pool.sort(key=lambda t: (t[0], t[1]))
        for _, label_idx, record in pool[:deficit]:
            selected[labels[label_idx]].append(record)

    ordered = tuple(record for label in labels for record in selected[label])
    realized = {label: len(selected[label]) for label in labels}
    available = {label: len(shuffled[label]) for label in labels}
    return SampleResult(ordered, quota, realized, available)
