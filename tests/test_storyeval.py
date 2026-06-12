from game_retrieval_bench.bench.queryset import Query
from game_retrieval_bench.bench.storyeval import evaluate_story
from game_retrieval_bench.retrieval.types import ScoredDoc


class PerfectRet:
    def __init__(self, answer):
        self.answer = answer  # query text -> ranked doc_ids

    def search(self, query, k):
        return [ScoredDoc(d, float(k - i)) for i, d in enumerate(self.answer[query])][:k]


def test_story_eval_overall_bucket_and_era():
    queryset = [Query("q1", "exact_term", "find g1", "single_target"),
                Query("q2", "conceptual", "find g2", "multi_graded")]
    qrels = {"q1": {"g1": 2, "g3": 1}, "q2": {"g2": 2}}
    corpus_eras = {"g1": "pre-2000", "g2": "2020+", "g3": "pre-2000"}
    strat = {"perfect": PerfectRet({"find g1": ["g1", "g3", "z"], "find g2": ["g2", "y"]})}
    res = evaluate_story(
        strat, queryset, qrels, corpus_eras, ks=(5,), ndcg_k=5, recall_era_k=5
    )["perfect"]
    assert res["overall"]["recall@5"] == 1.0
    assert res["overall"]["n"] == 2
    assert set(res["by_bucket"]) == {"exact_term", "conceptual"}
    assert res["by_bucket"]["exact_term"]["recall@5"] == 1.0
    assert res["recall@5_by_era"]["pre-2000"] == 1.0  # g1,g3 both retrieved
    assert res["recall@5_by_era"]["2020+"] == 1.0


def test_story_eval_partial_era_recall():
    queryset = [Query("q1", "exact_term", "find", "single_target")]
    qrels = {"q1": {"g1": 2, "g2": 2}}  # both relevant, both pre-2000
    corpus_eras = {"g1": "pre-2000", "g2": "pre-2000"}
    strat = {"miss": PerfectRet({"find": ["g1", "x", "y"]})}  # g2 missed at k=2
    res = evaluate_story(
        strat, queryset, qrels, corpus_eras, ks=(2,), ndcg_k=2, recall_era_k=2
    )["miss"]
    assert res["recall@2_by_era"]["pre-2000"] == 0.5  # 1 of 2 relevant pre-2000 docs retrieved
