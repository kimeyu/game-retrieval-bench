from game_retrieval_bench.bench.cost import (
    latency_summary,
    measure_build_time,
    measure_latency,
    percentile,
)


def test_percentile_known_values():
    assert percentile([10, 20, 30, 40, 50], 50) == 30
    assert percentile([10, 20, 30, 40], 50) == 25  # linear interpolation
    assert percentile([1, 2, 3, 4, 5], 0) == 1
    assert percentile([1, 2, 3, 4, 5], 100) == 5
    assert percentile([], 50) == 0.0
    assert percentile([7], 95) == 7


def test_measure_latency_counts_and_nonneg():
    class Fake:
        def __init__(self):
            self.calls = 0

        def search(self, q, k):
            self.calls += 1
            return []

    f = Fake()
    lat = measure_latency(f, ["a", "b", "c"], 10)
    assert f.calls == 3 and len(lat) == 3 and all(x >= 0 for x in lat)


def test_latency_summary():
    s = latency_summary([0.1, 0.2, 0.3])
    assert s["p50"] == 0.2 and s["n"] == 3.0
    assert abs(s["mean"] - 0.2) < 1e-9
    assert latency_summary([]) == {"p50": 0.0, "p95": 0.0, "mean": 0.0, "n": 0}


def test_measure_build_time():
    result, secs = measure_build_time(lambda: "built")
    assert result == "built" and secs >= 0
