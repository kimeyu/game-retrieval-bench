from game_retrieval_bench.retrieval.pipeline import TwoStagePipeline
from game_retrieval_bench.retrieval.types import ScoredDoc


class FakeRetriever:
    def __init__(self, ranked_ids):
        self._ids = ranked_ids

    def search(self, query, k):
        return [ScoredDoc(d, float(len(self._ids) - i)) for i, d in enumerate(self._ids)][:k]


def test_pipeline_fuses_bm25_and_dense():
    bm25 = FakeRetriever(["a", "b", "c"])
    dense = FakeRetriever(["b", "a", "d"])
    corpus = {"a": "", "b": "", "c": "", "d": ""}
    pipe = TwoStagePipeline(bm25, dense, corpus, reranker=None, shortlist_k=10)
    out = [d.doc_id for d in pipe.search("q", k=4)]
    assert out[:2] == ["a", "b"]  # both rank a,b high -> top 2 (tie-break a<b)


def test_pipeline_reranker_reorders_shortlist():
    bm25 = FakeRetriever(["a", "b", "c"])
    dense = FakeRetriever(["a", "b", "c"])
    corpus = {"a": "low", "b": "high match", "c": "low"}

    class Rer:
        name = "r"

        def score(self, query, docs):
            return [float(d.count("high")) for d in docs]

    pipe = TwoStagePipeline(bm25, dense, corpus, reranker=Rer(), shortlist_k=10)
    out = [d.doc_id for d in pipe.search("q", k=3)]
    assert out[0] == "b"  # reranker promotes the high-match doc


def test_pipeline_no_reranker_skips_stage_two():
    bm25 = FakeRetriever(["a", "b"])
    dense = FakeRetriever(["a", "b"])
    pipe = TwoStagePipeline(bm25, dense, {"a": "", "b": ""}, reranker=None)
    out = pipe.search("q", k=2)
    assert all(isinstance(x, ScoredDoc) for x in out)
    assert [x.doc_id for x in out] == ["a", "b"]


def test_pipeline_handles_short_shortlist():
    bm25 = FakeRetriever(["a"])
    dense = FakeRetriever(["a"])

    class Rer:
        name = "r"

        def score(self, query, docs):
            return [1.0] * len(docs)

    pipe = TwoStagePipeline(bm25, dense, {"a": ""}, reranker=Rer(), shortlist_k=50)
    assert [x.doc_id for x in pipe.search("q", k=10)] == ["a"]  # rerank whatever exists
