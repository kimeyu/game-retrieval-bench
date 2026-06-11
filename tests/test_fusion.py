from game_retrieval_bench.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_doc_ranked_high_in_both_lists_wins():
    a = ["x", "y", "z"]
    b = ["y", "x", "w"]
    # x and y both appear at ranks {1,2}, so they tie; tie-break is by doc_id ascending.
    assert reciprocal_rank_fusion([a, b])[:2] == ["x", "y"]


def test_rrf_rewards_appearing_in_multiple_lists():
    assert reciprocal_rank_fusion([["d", "e"], ["d", "f"]])[0] == "d"


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_deterministic_tie_break_by_doc_id():
    assert reciprocal_rank_fusion([["a"], ["b"]]) == ["a", "b"]
