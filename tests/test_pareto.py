from game_retrieval_bench.bench.pareto import format_pareto_table, pareto_frontier, plot_pareto


def test_pareto_frontier_non_dominated():
    pts = [
        {"name": "A", "quality": 0.70, "cost": 4000},
        {"name": "B", "quality": 0.72, "cost": 600},
        {"name": "C", "quality": 0.66, "cost": 130},
        {"name": "D", "quality": 0.59, "cost": 380},
    ]
    # B (top quality) and C (cheapest) are non-dominated; A and D are dominated.
    assert {p["name"] for p in pareto_frontier(pts)} == {"B", "C"}


def test_pareto_keeps_identical_points():
    pts = [{"name": "A", "quality": 0.7, "cost": 100}, {"name": "B", "quality": 0.7, "cost": 100}]
    assert len(pareto_frontier(pts)) == 2


def test_format_pareto_table_is_ascii_and_marks_frontier():
    pts = [
        {"name": "A", "quality": 0.70, "cost": 4000},
        {"name": "B", "quality": 0.72, "cost": 600},
    ]
    table = format_pareto_table(pts, pareto_frontier(pts))
    assert "A" in table and "B" in table
    assert "*" in table  # frontier marker
    assert all(ord(ch) < 128 for ch in table)


def test_plot_pareto_writes_png(tmp_path):
    pts = [
        {"name": "A", "quality": 0.70, "cost": 4000},
        {"name": "B", "quality": 0.72, "cost": 600},
    ]
    out = tmp_path / "pareto.png"
    plot_pareto(pts, pareto_frontier(pts), out)
    assert out.exists() and out.stat().st_size > 0
