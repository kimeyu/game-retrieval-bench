import pytest

from game_retrieval_bench.eval.correctness import assert_in_band, run_bm25_scifact


def test_assert_in_band_passes_inside():
    assert_in_band(0.65, 0.55, 0.75, "bm25 ndcg@10")  # must not raise


def test_assert_in_band_raises_outside():
    with pytest.raises(AssertionError):
        assert_in_band(0.20, 0.55, 0.75, "bm25 ndcg@10")


@pytest.mark.slow
def test_bm25_scifact_in_published_band():
    metrics = run_bm25_scifact()
    # Published BM25 SciFact nDCG@10 is ~0.62-0.69; a generous band still catches a
    # broken implementation (which would score near 0).
    assert_in_band(metrics["ndcg@10"], 0.55, 0.75, "BM25 SciFact nDCG@10")
    assert metrics["n_queries"] == 300
