import random

from game_retrieval_bench.config import ERA_BUCKETS, QualityFloors, StrataConfig, era_date_range
from game_retrieval_bench.fetch_corpus import build_corpus, gather_candidates


def make_detail(i, year, words=40, ratings=50):
    return {
        "id": i,
        "name": f"Game {i}",
        "description_raw": " ".join(["word"] * words),
        "released": f"{year}-01-01",
        "ratings_count": ratings,
        "genres": [{"name": "Action"}],
        "tags": [],
        "developers": [{"name": "Studio"}],
        "platforms": [{"platform": {"name": "PC"}}],
    }


def english(_text):
    return ("en", 0.99)


class FakeClient:
    """Models each era as a popularity-ranked list of detail dicts (index == rank)."""

    def __init__(self, era_games, page_size=40):
        self.era_games = era_games            # dates_string -> ranked list of detail dicts
        self.page_size = page_size
        self.detail_calls = 0

    def count_games(self, *, dates, ordering="-added", page_size=40):
        return len(self.era_games.get(dates, []))

    def get_list_page(self, *, dates, page, ordering="-added", page_size=40):
        games = self.era_games.get(dates, [])
        start = (page - 1) * page_size
        return [
            {"id": g["id"], "ratings_count": g["ratings_count"]}
            for g in games[start : start + page_size]
        ]

    def get_game(self, game_id):
        self.detail_calls += 1
        for games in self.era_games.values():
            for g in games:
                if g["id"] == game_id:
                    return g
        raise KeyError(game_id)


def _era_client(label, games):
    dates_for = {lbl: era_date_range(lo, hi) for lbl, lo, hi in ERA_BUCKETS}
    era_games = {d: [] for d in dates_for.values()}
    era_games[dates_for[label]] = games
    return FakeClient(era_games)


def test_gather_log_stratifies_across_popularity_magnitudes():
    # 1000 games spanning 3 popularity decades; id == 0-based rank, all passing floors.
    client = _era_client("2000-2004", [make_detail(i, 2002) for i in range(1000)])
    config = StrataConfig(per_stratum_quota=20, seed=0)  # target = 30 bands over 3 decades
    by_era, _excluded, _fetched = gather_candidates(
        client, config, QualityFloors(min_ratings_count=5), english, rng=random.Random(0)
    )
    ranks = [r.id + 1 for r in by_era["2000-2004"]]  # 1-based popularity rank
    head = sum(1 for r in ranks if r < 10)            # most popular decade
    mid = sum(1 for r in ranks if 10 <= r < 100)
    tail = sum(1 for r in ranks if 100 <= r < 1000)
    assert head >= 3 and mid >= 3 and tail >= 3       # every magnitude represented
    assert tail <= 0.6 * len(ranks)                   # NOT tail-dominated (unlike uniform-rank)


def test_gather_underfills_and_filters_junk_tail():
    # Only the first 20 of 100 clear the ratings floor; the rest are junk (ratings 1).
    games = [make_detail(i, 2002, ratings=(50 if i < 20 else 1)) for i in range(100)]
    client = _era_client("2000-2004", games)
    config = StrataConfig(per_stratum_quota=10, seed=0)  # target 15, only 20 passable
    by_era, excluded, _fetched = gather_candidates(
        client, config, QualityFloors(min_ratings_count=5), english, rng=random.Random(0)
    )
    kept = by_era["2000-2004"]
    assert kept                              # found the passable head
    assert all(r.id < 20 for r in kept)      # only floor-passing games retained
    assert excluded["low_ratings"] > 0       # junk tail was sampled and excluded


def test_gather_reports_progress():
    client = _era_client("2000-2004", [make_detail(i, 2002) for i in range(60)])
    messages = []
    gather_candidates(
        client,
        StrataConfig(per_stratum_quota=10, seed=0),
        QualityFloors(min_ratings_count=5),
        english,
        on_progress=messages.append,
        rng=random.Random(0),
    )
    assert messages
    assert any("2000-2004" in m for m in messages)
    assert any("done" in m for m in messages)


def test_gather_is_deterministic_for_a_seed():
    client = _era_client("2000-2004", [make_detail(i, 2002) for i in range(120)])
    floors = QualityFloors(min_ratings_count=5)
    config = StrataConfig(per_stratum_quota=10, seed=0)
    a, _, _ = gather_candidates(client, config, floors, english, rng=random.Random(config.seed))
    b, _, _ = gather_candidates(client, config, floors, english, rng=random.Random(config.seed))
    assert [r.id for r in a["2000-2004"]] == [r.id for r in b["2000-2004"]]


def test_build_corpus_end_to_end_builds_manifest():
    dates_for = {lbl: era_date_range(lo, hi) for lbl, lo, hi in ERA_BUCKETS}
    era_games = {d: [] for d in dates_for.values()}
    era_games[dates_for["2000-2004"]] = [make_detail(i, 2002) for i in range(60)]
    era_games[dates_for["2020+"]] = [make_detail(200 + i, 2021) for i in range(60)]
    client = FakeClient(era_games)
    config = StrataConfig(per_stratum_quota=10, seed=0)
    records, manifest = build_corpus(
        client,
        config,
        QualityFloors(min_ratings_count=5),
        detect_language=english,
        fetched_at="2026-06-10T00:00:00+00:00",
    )
    assert manifest["fetched_at"] == "2026-06-10T00:00:00+00:00"
    assert manifest["corpus_size"] == len(records)
    assert 0 < len(records) <= 10 * len(ERA_BUCKETS)
    assert manifest["realized_distribution"]["2000-2004"]["realized"] > 0
    assert manifest["realized_distribution"]["2020+"]["realized"] > 0


def test_gather_caps_to_reachable_window_and_tolerates_empty_deep_pages():
    dates_for = {lbl: era_date_range(lo, hi) for lbl, lo, hi in ERA_BUCKETS}
    d = dates_for["pre-2000"]
    reachable = [make_detail(i, 1995) for i in range(300)]  # only 300 actually reachable

    class CappedClient(FakeClient):
        def count_games(self, *, dates, ordering="-added", page_size=40):
            return 39090 if dates == d else 0           # huge reported count, like real RAWG

        def get_list_page(self, *, dates, page, ordering="-added", page_size=40):
            if dates != d:
                return []
            start = (page - 1) * page_size
            if start >= len(reachable):
                return []                                # deep pages empty (post-404 tolerance)
            return [
                {"id": g["id"], "ratings_count": g["ratings_count"]}
                for g in reachable[start : start + page_size]
            ]

    client = CappedClient({d: reachable})
    config = StrataConfig(per_stratum_quota=10, seed=0, max_result_window=600)  # > reachable 300
    by_era, _excluded, _fetched = gather_candidates(
        client, config, QualityFloors(min_ratings_count=5), english, rng=random.Random(0)
    )
    assert by_era["pre-2000"]                            # found the reachable games
    assert all(r.id < 300 for r in by_era["pre-2000"])  # never indexed past reachable; no crash
