from game_retrieval_bench.config import QualityFloors, StrataConfig
from game_retrieval_bench.fetch_corpus import build_corpus, gather_candidates


class FakeClient:
    """Returns list items per era and detail records by id, no network."""

    def __init__(self, list_by_dates, details):
        self.list_by_dates = list_by_dates    # dates_string -> list of list-items
        self.details = details                # id -> detail dict

    def list_games(self, *, dates, ordering="-added", page_size=40, max_pages=25):
        yield from self.list_by_dates.get(dates, [])

    def get_game(self, game_id):
        return self.details[game_id]


def english(_text):
    return ("en", 0.99)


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


def build_fake_client():
    from game_retrieval_bench.config import ERA_BUCKETS, era_date_range

    ranges = {label: era_date_range(lo, hi) for label, lo, hi in ERA_BUCKETS}
    details = {}
    list_by_dates = {r: [] for r in ranges.values()}
    # 2000-2004: 5 good candidates (== quota, no cap, no leftovers)
    for i in range(5):
        details[i] = make_detail(i, 2002)
        list_by_dates[ranges["2000-2004"]].append({"id": i, "ratings_count": 50})
    # 2020+: 3 good candidates
    for i in range(100, 103):
        details[i] = make_detail(i, 2021)
        list_by_dates[ranges["2020+"]].append({"id": i, "ratings_count": 50})
    # 2020+: 1 junk below the ratings floor -> excluded before detail fetch
    list_by_dates[ranges["2020+"]].append({"id": 999, "ratings_count": 1})
    return FakeClient(list_by_dates, details)


def test_gather_candidates_applies_cheap_then_full_floors():
    client = build_fake_client()
    floors = QualityFloors(min_ratings_count=5)
    config = StrataConfig(per_stratum_quota=5)
    by_era, excluded, fetched = gather_candidates(client, config, floors, english)
    assert len(by_era["2000-2004"]) == 5
    assert len(by_era["2020+"]) == 3
    assert excluded["low_ratings"] == 1   # id=999 junk, skipped before detail fetch
    assert fetched == 8                    # details fetched only for the 8 non-junk items


def test_build_corpus_samples_and_builds_manifest():
    client = build_fake_client()
    floors = QualityFloors(min_ratings_count=5)
    config = StrataConfig(per_stratum_quota=5, seed=0)
    records, manifest = build_corpus(
        client, config, floors, detect_language=english, fetched_at="2026-06-10T00:00:00+00:00"
    )
    # 2000-2004 has 5 (== quota), 2020+ has 3; no other eras populated -> no
    # leftovers, so redistribution adds nothing. Total = 5 + 3 = 8.
    assert manifest["realized_distribution"]["2000-2004"]["realized"] == 5
    assert manifest["realized_distribution"]["2020+"]["realized"] == 3
    assert len(records) == 8
    assert manifest["corpus_size"] == 8
    assert manifest["rawg_candidates_fetched"] == 8
    assert manifest["fetched_at"] == "2026-06-10T00:00:00+00:00"
