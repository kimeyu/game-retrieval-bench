import random

from game_retrieval_bench.config import StrataConfig
from game_retrieval_bench.rawg.models import GameRecord
from game_retrieval_bench.rawg.sampling import sample_corpus, stratify


def rec(i, year):
    return GameRecord(i, f"G{i}", "d", (), (), (), (), f"{year}-01-01", 10)


def test_stratify_buckets_by_era():
    records = [rec(1, 1995), rec(2, 2003), rec(3, 2021), rec(4, 1990)]
    buckets = stratify(records)
    assert {r.id for r in buckets["pre-2000"]} == {1, 4}
    assert {r.id for r in buckets["2000-2004"]} == {2}
    assert {r.id for r in buckets["2020+"]} == {3}


def test_stratify_drops_records_without_year():
    buckets = stratify([GameRecord(9, "G9", "d", (), (), (), (), None, 10)])
    assert all(len(v) == 0 for v in buckets.values())


def test_sample_respects_quota_when_all_strata_full():
    buckets = {
        "pre-2000": [rec(i, 1995) for i in range(10)],
        "2000-2004": [rec(100 + i, 2002) for i in range(10)],
        "2005-2009": [rec(200 + i, 2007) for i in range(10)],
        "2010-2014": [rec(300 + i, 2012) for i in range(10)],
        "2015-2019": [rec(400 + i, 2017) for i in range(10)],
        "2020+": [rec(500 + i, 2021) for i in range(10)],
    }
    cfg = StrataConfig(per_stratum_quota=5, seed=0)
    result = sample_corpus(buckets, cfg, random.Random(cfg.seed))
    assert len(result.selected) == 30
    assert all(result.realized[label] == 5 for label in result.realized)


def test_sample_redistributes_shortfall_to_nearest_era():
    # pre-2000 under-fills (only 1 candidate); its 4-deficit should be pulled
    # from 2000-2004 (nearest) before farther eras.
    buckets = {
        "pre-2000": [rec(1, 1995)],
        "2000-2004": [rec(100 + i, 2002) for i in range(20)],
        "2005-2009": [rec(200 + i, 2007) for i in range(20)],
        "2010-2014": [],
        "2015-2019": [],
        "2020+": [],
    }
    cfg = StrataConfig(per_stratum_quota=5, seed=0)
    result = sample_corpus(buckets, cfg, random.Random(cfg.seed))
    # global target = 5 * 6 = 30, available = 1 + 20 + 20 = 41 -> fill all 30
    assert len(result.selected) == 30
    assert result.realized["pre-2000"] == 1
    # nearest-era-first: 2000-2004 absorbs more of the deficit than 2005-2009
    assert result.realized["2000-2004"] >= result.realized["2005-2009"]


def test_sample_is_deterministic_for_a_seed():
    buckets = {"2000-2004": [rec(i, 2002) for i in range(50)]}
    for label, _, _ in [("pre-2000", 0, 0)]:
        buckets.setdefault(label, [])
    cfg = StrataConfig(per_stratum_quota=10, seed=7)
    a = sample_corpus(buckets, cfg, random.Random(cfg.seed))
    b = sample_corpus(buckets, cfg, random.Random(cfg.seed))
    assert [r.id for r in a.selected] == [r.id for r in b.selected]
