import json

from game_retrieval_bench.config import QualityFloors, StrataConfig
from game_retrieval_bench.corpus.manifest import (
    build_manifest,
    capture_environment,
    write_manifest,
)
from game_retrieval_bench.rawg.models import GameRecord
from game_retrieval_bench.rawg.sampling import SampleResult


def sample_result():
    selected = (GameRecord(1, "A", "d", (), (), (), (), "2001-01-01", 9),)
    return SampleResult(
        selected=selected,
        target_per_stratum=5,
        realized={"2000-2004": 1},
        available={"2000-2004": 3},
    )


def test_capture_environment_has_required_keys():
    env = capture_environment()
    assert "python_version" in env
    assert "cpu_core_count" in env
    assert "cpu_model" in env
    assert "library_versions" in env


def test_build_manifest_shape():
    manifest = build_manifest(
        fetched_at="2026-06-10T00:00:00+00:00",
        sample_result=sample_result(),
        floors=QualityFloors(),
        config=StrataConfig(),
        fetched_count=42,
        excluded_counts={"too_short": 3, "non_english": 1},
    )
    assert manifest["fetched_at"] == "2026-06-10T00:00:00+00:00"
    assert manifest["corpus_size"] == 1
    assert manifest["rawg_candidates_fetched"] == 42
    assert manifest["realized_distribution"]["2000-2004"]["realized"] == 1
    assert manifest["realized_distribution"]["2000-2004"]["target"] == 5
    assert manifest["excluded_counts_by_reason"]["too_short"] == 3
    assert manifest["strata_config"]["per_stratum_quota"] == StrataConfig().per_stratum_quota


def test_write_manifest_is_ascii_and_valid_json(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = build_manifest(
        fetched_at="2026-06-10T00:00:00+00:00",
        sample_result=sample_result(),
        floors=QualityFloors(),
        config=StrataConfig(),
        fetched_count=1,
        excluded_counts={},
    )
    write_manifest(path, manifest)
    raw = path.read_bytes()
    assert all(b < 128 for b in raw)
    assert json.loads(path.read_text(encoding="utf-8"))["corpus_size"] == 1
