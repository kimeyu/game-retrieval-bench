from game_retrieval_bench.config import (
    ERA_BUCKETS,
    QualityFloors,
    StrataConfig,
    era_date_range,
    era_for_year,
    released_year,
)


def test_era_buckets_are_ordered_and_cover_expected_labels():
    labels = [label for label, _, _ in ERA_BUCKETS]
    assert labels == ["pre-2000", "2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020+"]


def test_era_for_year_boundaries():
    assert era_for_year(1998) == "pre-2000"
    assert era_for_year(1999) == "pre-2000"
    assert era_for_year(2000) == "2000-2004"
    assert era_for_year(2004) == "2000-2004"
    assert era_for_year(2019) == "2015-2019"
    assert era_for_year(2020) == "2020+"
    assert era_for_year(2030) == "2020+"


def test_released_year_parses_iso_date_or_none():
    assert released_year("1997-09-30") == 1997
    assert released_year(None) is None
    assert released_year("") is None
    assert released_year("garbage") is None


def test_era_date_range_uses_fixed_ends_for_open_buckets():
    assert era_date_range("pre-2000", None, 1999) == "1900-01-01,1999-12-31"
    assert era_date_range("2000-2004", 2000, 2004) == "2000-01-01,2004-12-31"
    start, end = era_date_range("2020+", 2020, None).split(",")
    assert start == "2020-01-01"
    assert end >= "2026-01-01"  # open end uses today; never before 2026


def test_defaults_are_sane():
    floors = QualityFloors()
    assert floors.language == "en"
    assert floors.min_description_words > 0
    assert floors.min_ratings_count >= 0
    cfg = StrataConfig()
    assert cfg.per_stratum_quota > 0
    assert isinstance(cfg.seed, int)
