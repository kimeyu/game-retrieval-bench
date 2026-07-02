from __future__ import annotations

from pathlib import Path


def pareto_frontier(points: list[dict]) -> list[dict]:
    """Non-dominated points: higher quality is better, lower cost is better.

    A point is dominated if another is at least as good on both axes and strictly
    better on at least one.
    """
    frontier = []
    for point in points:
        dominated = any(
            other is not point
            and other["quality"] >= point["quality"]
            and other["cost"] <= point["cost"]
            and (other["quality"] > point["quality"] or other["cost"] < point["cost"])
            for other in points
        )
        if not dominated:
            frontier.append(point)
    return frontier


def format_pareto_table(points: list[dict], frontier: list[dict]) -> str:
    """Plain-ASCII table, highest quality first; '*' marks Pareto-frontier rows."""
    frontier_names = {p["name"] for p in frontier}
    lines = [f"{'strategy':<20} {'quality':>8} {'cost':>10}  frontier"]
    for point in sorted(points, key=lambda x: -x["quality"]):
        mark = "*" if point["name"] in frontier_names else " "
        row = f"{point['name']:<20} {point['quality']:>8.4f} {point['cost']:>10.2f}    {mark}"
        lines.append(row)
    return "\n".join(lines)


def plot_pareto(points: list[dict], frontier: list[dict], path) -> None:
    """Scatter quality vs cost; frontier points circled, others x'd. Saves a PNG (Agg)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frontier_names = {p["name"] for p in frontier}
    fig, ax = plt.subplots()
    for point in points:
        on_frontier = point["name"] in frontier_names
        ax.scatter(point["cost"], point["quality"], marker=("o" if on_frontier else "x"))
        ax.annotate(point["name"], (point["cost"], point["quality"]))
    # Costs span orders of magnitude (sub-ms lexical lookup to multi-second rerank), so a
    # log axis keeps the cheap strategies from collapsing into one point at the left edge.
    ax.set_xscale("log")
    ax.set_xlabel("cost (p95 query latency, s; log scale)")
    ax.set_ylabel("quality (nDCG@10)")
    ax.set_title("Quality vs cost (Pareto frontier marked)")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
