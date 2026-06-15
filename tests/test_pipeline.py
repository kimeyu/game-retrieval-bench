from game_retrieval_bench.retrieval.pipeline import TwoStagePipeline
from game_retrieval_bench.retrieval.types import ScoredDoc


class FakeRetriever:
    def __init__(self, ranked_ids, stage_keys=("stage",)):
        self._ids = ranked_ids
        self._stage_keys = stage_keys

    def search(self, query, k):
        return [ScoredDoc(d, float(len(self._ids) - i)) for i, d in enumerate(self._ids)][:k]

    def search_timed(self, query, k):
        return self.search(query, k), {key: 0.1 for key in self._stage_keys}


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


def _timed_pipe(reranker=None):
    bm25 = FakeRetriever(["a", "b"], stage_keys=["bm25"])
    dense = FakeRetriever(["a", "b"], stage_keys=["dense_embed", "dense_search"])
    return TwoStagePipeline(bm25, dense, {"a": "", "b": ""}, reranker=reranker, shortlist_k=10)


def test_pipeline_search_timed_fused_schema():
    pipe = _timed_pipe()
    results, timings = pipe.search_timed("q", k=2)
    assert set(timings) == {"bm25", "dense_embed", "dense_search", "fuse"}
    # same ranking as the untimed path
    assert [d.doc_id for d in results] == [d.doc_id for d in pipe.search("q", k=2)]


def test_pipeline_search_timed_reranked_adds_rerank_key():
    class Rer:
        name = "r"

        def score(self, query, docs):
            return [1.0] * len(docs)

    _, timings = _timed_pipe(reranker=Rer()).search_timed("q", k=2)
    assert set(timings) == {"bm25", "dense_embed", "dense_search", "fuse", "rerank"}
