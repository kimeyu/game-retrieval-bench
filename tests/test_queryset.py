import json

import pytest

from game_retrieval_bench.bench.queryset import Query, bucket_counts, load_queryset


def _write(path, entries):
    path.write_text(json.dumps(entries), encoding="utf-8")


def test_load_valid_queryset(tmp_path):
    p = tmp_path / "q.json"
    _write(p, [
        {"query_id": "q1", "bucket": "exact_term", "text": "Hades",
         "relevant_set_shape": "single_target"},
        {"query_id": "q2", "bucket": "conceptual", "text": "cozy farming sim",
         "relevant_set_shape": "multi_graded"},
    ])
    qs = load_queryset(p)
    assert len(qs) == 2 and isinstance(qs[0], Query) and qs[1].bucket == "conceptual"


def test_unknown_bucket_raises(tmp_path):
    p = tmp_path / "q.json"
    _write(p, [{"query_id": "q1", "bucket": "nonsense", "text": "x",
                "relevant_set_shape": "single_target"}])
    with pytest.raises(ValueError, match="bucket"):
        load_queryset(p)


def test_unknown_shape_raises(tmp_path):
    p = tmp_path / "q.json"
    _write(p, [{"query_id": "q1", "bucket": "exact_term", "text": "x",
                "relevant_set_shape": "huge"}])
    with pytest.raises(ValueError, match="shape"):
        load_queryset(p)


def test_duplicate_query_id_raises(tmp_path):
    p = tmp_path / "q.json"
    _write(p, [
        {"query_id": "dup", "bucket": "exact_term", "text": "a",
         "relevant_set_shape": "single_target"},
        {"query_id": "dup", "bucket": "paraphrase", "text": "b",
         "relevant_set_shape": "single_target"},
    ])
    with pytest.raises(ValueError, match="duplicate"):
        load_queryset(p)


def test_bucket_counts(tmp_path):
    p = tmp_path / "q.json"
    _write(p, [
        {"query_id": "q1", "bucket": "exact_term", "text": "a",
         "relevant_set_shape": "single_target"},
        {"query_id": "q2", "bucket": "exact_term", "text": "b",
         "relevant_set_shape": "single_target"},
        {"query_id": "q3", "bucket": "conceptual", "text": "c",
         "relevant_set_shape": "multi_graded"},
    ])
    assert bucket_counts(load_queryset(p)) == {"exact_term": 2, "conceptual": 1}


def test_committed_template_parses():
    from game_retrieval_bench.config import DATA_DIR
    load_queryset(DATA_DIR / "queries.json")  # the committed template must be valid
