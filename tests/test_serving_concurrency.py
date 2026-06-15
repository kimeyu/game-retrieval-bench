import concurrent.futures

from game_retrieval_bench.retrieval.types import ScoredDoc
from game_retrieval_bench.serving import _Pipeline


class FakeRetriever:
    """Returns docs[:k]; no models, no shared mutable state."""

    def __init__(self, docs: list[ScoredDoc]) -> None:
        self.docs = docs

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        return self.docs[:k]

    def search_timed(self, query: str, k: int) -> tuple[list[ScoredDoc], dict[str, float]]:
        return self.search(query, k), {"fake": 0.1}


def _pipeline() -> _Pipeline:
    docs = [ScoredDoc(str(i), float(10 - i)) for i in range(1, 6)]
    names = ("bm25", "dense", "fused", "reranked")
    strategies = {name: FakeRetriever(list(docs)) for name in names}
    titles = {str(i): f"t{i}" for i in range(1, 6)}
    return _Pipeline(strategies, titles)


def test_concurrent_search_matches_serial():
    """A shared pipeline served from a thread pool must give each call the same answer it
    would get serially -- i.e. search() is reentrant with no cross-request contamination."""
    pipe = _pipeline()
    strategies = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    inputs = [(f"q{i}", strategies[i % 4], (i % 5) + 1) for i in range(200)]

    serial = [pipe.search(q, s, k) for q, s, k in inputs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(pool.map(lambda args: pipe.search(*args), inputs))

    for (_, strat, k), expected, got in zip(inputs, serial, parallel, strict=True):
        assert got.strategy_used == expected.strategy_used == strat
        assert [r.game_id for r in got.results] == [r.game_id for r in expected.results]
        assert len(got.results) == min(k, 5)
