from game_retrieval_bench.bench.pooling import generate_pools
from game_retrieval_bench.bench.queryset import Query
from game_retrieval_bench.retrieval.types import ScoredDoc


class FakeRet:
    def __init__(self, ranked):
        self.ranked = ranked

    def search(self, query, k):
        return [ScoredDoc(d, float(len(self.ranked) - i)) for i, d in enumerate(self.ranked)][:k]


def test_pool_is_deduped_union_of_topk():
    strategies = {"a": FakeRet(["g1", "g2", "g3"]), "b": FakeRet(["g2", "g4"])}
    qs = [Query("q1", "exact_term", "x", "single_target")]
    # a top2 = g1,g2 ; b top2 = g2,g4 ; union = {g1,g2,g4}
    assert generate_pools(strategies, qs, k=2)["q1"] == ["g1", "g2", "g4"]


def test_pool_respects_k():
    strategies = {"a": FakeRet(["g1", "g2", "g3", "g4", "g5"])}
    qs = [Query("q1", "exact_term", "x", "single_target")]
    assert set(generate_pools(strategies, qs, k=3)["q1"]) == {"g1", "g2", "g3"}


def test_pool_one_entry_per_query():
    strategies = {"a": FakeRet(["g1"])}
    qs = [
        Query("q1", "exact_term", "x", "single_target"),
        Query("q2", "conceptual", "y", "multi_graded"),
    ]
    assert set(generate_pools(strategies, qs, k=5)) == {"q1", "q2"}
