import io
import json
import random

from game_retrieval_bench.bench.judging import (
    _force_utf8_stdout,
    judge_query,
    recheck,
    run_judging,
    summarize_recheck,
)
from game_retrieval_bench.bench.queryset import Query


def test_force_utf8_stdout_lets_a_cp1252_stream_print_emoji():
    # a real TextIOWrapper opened as cp1252 (mirrors a legacy Windows console) cannot encode
    # an emoji; after hardening it must accept the corpus' non-ASCII text without raising.
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    _force_utf8_stdout(stream)
    stream.write("water \U0001f4a6 tag")  # would raise on cp1252
    stream.flush()
    assert "water" in raw.getvalue().decode("utf-8")


def test_force_utf8_stdout_is_noop_without_reconfigure():
    class Bare:
        pass

    _force_utf8_stdout(Bare())  # must not raise when the stream can't be reconfigured


def test_judge_query_collects_a_grade_per_candidate():
    corpus = {"g1": "doc one", "g2": "doc two", "g3": "doc three"}
    q = Query("q1", "exact_term", "x", "single_target")
    inputs = iter(["2", "0", "1"])
    outputs = []
    grades = judge_query(q, ["g1", "g2", "g3"], corpus, random.Random(0),
                         lambda prompt: next(inputs), outputs.append)
    assert set(grades) == {"g1", "g2", "g3"}
    assert sorted(grades.values()) == [0, 1, 2]
    assert any("doc one" in o for o in outputs)  # full rendered doc shown


def test_judge_query_rejects_invalid_then_accepts():
    inputs = iter(["5", "nope", "1"])
    grades = judge_query(Query("q1", "exact_term", "x", "single_target"), ["g1"],
                         {"g1": "d"}, random.Random(0), lambda p: next(inputs), lambda s: None)
    assert grades == {"g1": 1}


def test_judge_query_presentation_is_shuffled_blind():
    corpus = {f"g{i}": f"doc{i}" for i in range(10)}
    seen = []

    def cap(s):
        s = s.strip()
        if s.startswith("doc") and s[3:].isdigit():
            seen.append(int(s[3:]))

    inputs = iter(["1"] * 10)
    judge_query(Query("q1", "conceptual", "x", "multi_graded"), [f"g{i}" for i in range(10)],
                corpus, random.Random(0), lambda p: next(inputs), cap)
    assert len(seen) == 10 and seen != list(range(10))  # shuffled, not the pool's order


def test_run_judging_is_resumable(tmp_path):
    corpus = {"g1": "a", "g2": "b"}
    qs = [Query("q1", "exact_term", "x", "single_target"),
          Query("q2", "conceptual", "y", "multi_graded")]
    pools = {"q1": ["g1"], "q2": ["g2"]}
    path = tmp_path / "qrels.json"
    run_judging(qs, pools, corpus, path, input_fn=lambda p: "1", output_fn=lambda s: None)

    def boom(p):
        raise AssertionError("should not prompt for an already-judged query")

    run_judging(qs, pools, corpus, path, input_fn=boom, output_fn=lambda s: None)
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert {r["query_id"] for r in rows} == {"q1", "q2"}
    assert all(r["grade"] == 1 for r in rows)


def test_recheck_returns_per_pair_original_and_new():
    qs = [Query("q1", "exact_term", "x", "single_target")]
    corpus = {"g1": "a", "g2": "b", "g3": "c"}
    rows = [{"query_id": "q1", "game_id": "g1", "grade": 2},
            {"query_id": "q1", "game_id": "g2", "grade": 0},
            {"query_id": "q1", "game_id": "g3", "grade": 1}]
    truth = {"a": 2, "b": 0, "c": 1}
    same = recheck(rows, qs, corpus, 3, 0, lambda q, doc: truth[doc])
    assert len(same) == 3 and all(r["original"] == r["new"] for r in same)
    all_ones = recheck(rows, qs, corpus, 3, 0, lambda q, doc: 1)
    assert all(r["new"] == 1 for r in all_ones)
    assert sum(1 for r in all_ones if r["original"] == r["new"]) == 1  # only g3 was a 1


def test_summarize_recheck_classifies_adjacent_vs_swing():
    results = [
        {"query_id": "q", "game_id": "a", "original": 2, "new": 2},  # agree
        {"query_id": "q", "game_id": "b", "original": 1, "new": 2},  # adjacent (1-step)
        {"query_id": "q", "game_id": "c", "original": 0, "new": 2},  # two-grade swing
    ]
    s = summarize_recheck(results)
    assert (s["agree"], s["total"], s["adjacent"]) == (1, 3, 1)
    assert len(s["swings"]) == 1 and s["swings"][0]["game_id"] == "c"
