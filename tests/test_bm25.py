from game_retrieval_bench.retrieval.bm25 import BM25Retriever
from game_retrieval_bench.retrieval.types import ScoredDoc


def test_bm25_ranks_lexical_match_first():
    corpus = {
        "d1": "the cat sat on the mat",
        "d2": "dogs run in the park",
        "d3": "quantum physics lecture notes",
    }
    results = BM25Retriever(corpus).search("cat mat", k=3)
    assert isinstance(results[0], ScoredDoc)
    assert results[0].doc_id == "d1"          # lexical match ranks first


def test_bm25_truncates_to_k():
    corpus = {f"d{i}": f"word{i} common term" for i in range(5)}
    results = BM25Retriever(corpus).search("common", k=2)
    assert len(results) == 2


def test_bm25_empty_corpus_returns_empty():
    assert BM25Retriever({}).search("anything", k=5) == []


def test_bm25_k_larger_than_corpus():
    corpus = {"a": "alpha beta", "b": "gamma delta"}
    results = BM25Retriever(corpus).search("alpha", k=10)
    assert len(results) <= 2


def test_bm25_search_timed_reports_single_stage_and_matches_search():
    corpus = {"d1": "the cat sat on the mat", "d2": "dogs run in the park"}
    retriever = BM25Retriever(corpus)
    results, timings = retriever.search_timed("cat mat", k=2)
    assert set(timings) == {"bm25"} and timings["bm25"] >= 0.0
    assert [d.doc_id for d in results] == [d.doc_id for d in retriever.search("cat mat", k=2)]
