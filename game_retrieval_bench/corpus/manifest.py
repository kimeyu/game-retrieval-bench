from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from game_retrieval_bench.config import ERA_BUCKETS, QualityFloors, StrataConfig
from game_retrieval_bench.rawg.sampling import SampleResult

_TRACKED_LIBS = ("httpx", "python-dotenv", "langdetect")


def capture_environment() -> dict[str, Any]:
    libs: dict[str, str] = {}
    for name in _TRACKED_LIBS:
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = "not-installed"
    return {
        "python_version": sys.version.split()[0],
        "cpu_model": platform.processor() or "unknown",
        "cpu_core_count": os.cpu_count() or 0,
        "platform": platform.platform(),
        "library_versions": libs,
    }


def build_manifest(
    *,
    fetched_at: str,
    sample_result: SampleResult,
    floors: QualityFloors,
    config: StrataConfig,
    fetched_count: int,
    excluded_counts: dict[str, int],
) -> dict[str, Any]:
    return {
        "fetched_at": fetched_at,
        "seed": config.seed,
        "rawg_candidates_fetched": fetched_count,
        "strata_config": {
            "era_buckets": [list(bucket) for bucket in ERA_BUCKETS],
            "per_stratum_quota": config.per_stratum_quota,
            "candidate_buffer": config.candidate_buffer,
            "max_tries_per_band": config.max_tries_per_band,
            "max_result_window": config.max_result_window,
        },
        "quality_floors": asdict(floors),
        "realized_distribution": {
            label: {
                "target": sample_result.target_per_stratum,
                "realized": sample_result.realized.get(label, 0),
                "available": sample_result.available.get(label, 0),
            }
            for label, _, _ in ERA_BUCKETS
        },
        "excluded_counts_by_reason": excluded_counts,
        "corpus_size": len(sample_result.selected),
        "environment": capture_environment(),
    }


def write_manifest(path: Path | str, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
