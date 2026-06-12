from __future__ import annotations

import time
from collections.abc import Callable


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile (p in [0, 100]); 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def measure_latency(retriever, query_texts: list[str], k: int) -> list[float]:
    """Per-query search latency in seconds (tail latency is the production-relevant number)."""
    latencies: list[float] = []
    for text in query_texts:
        start = time.perf_counter()
        retriever.search(text, k)
        latencies.append(time.perf_counter() - start)
    return latencies


def latency_summary(latencies: list[float]) -> dict[str, float]:
    """p50 / p95 / mean / n over a list of per-query latencies."""
    if not latencies:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "n": 0}
    return {
        "p50": percentile(latencies, 50),
        "p95": percentile(latencies, 95),
        "mean": sum(latencies) / len(latencies),
        "n": float(len(latencies)),
    }


def measure_build_time(build_fn: Callable[[], object]) -> tuple[object, float]:
    """Run build_fn (e.g. construct a retriever/index) and return (result, seconds)."""
    start = time.perf_counter()
    result = build_fn()
    return result, time.perf_counter() - start
