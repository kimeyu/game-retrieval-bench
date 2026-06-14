"""Corpus browse helper -- a query-authoring aid for the story track.

Authoring intent-first queries (grading methodology Sec 3) is easier when you can
skim what the corpus actually contains and gauge how many games sit in a concept
cluster (so you know whether a conceptual query will have enough graded matches
for nDCG to carry signal). Two front-ends share the same pure filter core:

  * a CLI text table:  python -m game_retrieval_bench.bench.browse --text roguelike --era 2020+
  * a self-contained GUI:  python -m game_retrieval_bench.bench.browse --html

`--html` writes a double-clickable corpus_browser.html into the gitignored
data/cache/ dir: the whole corpus is embedded as JSON with vanilla-JS live
filtering, so it runs from file:// with no server and no runtime dependency. The
committed Python stays ASCII; the generated file (which carries RAWG text) is
gitignored, honoring the no-redistribution rule (design Sec 3.4).

filter_games / matches / summarize are pure and unit-tested; the CLI and the HTML
generator are thin wiring over them.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from collections import Counter
from pathlib import Path

from game_retrieval_bench.bench.corpus import load_game_records
from game_retrieval_bench.config import CACHE_DIR, ERA_BUCKETS, era_for_year, released_year
from game_retrieval_bench.rawg.models import GameRecord
from game_retrieval_bench.renderer import render_document

ERA_ORDER: tuple[str, ...] = tuple(label for label, _, _ in ERA_BUCKETS) + ("unknown",)


def record_era(record: GameRecord) -> str:
    """Era stratum label for a record; 'unknown' when the year is missing/unparseable."""
    return era_for_year(released_year(record.released)) or "unknown"


def _haystack(record: GameRecord) -> str:
    """Lowercased free-text field used for substring search (the fields a reader scans)."""
    parts = [
        record.title,
        record.description_raw,
        " ".join(record.genres),
        " ".join(record.tags),
        " ".join(record.developers),
    ]
    return " ".join(parts).lower()


def matches(
    record: GameRecord,
    *,
    text: str | None = None,
    genre: str | None = None,
    tag: str | None = None,
    era: str | None = None,
) -> bool:
    """True if a record passes every supplied filter (case-insensitive). Pure."""
    if text and text.lower() not in _haystack(record):
        return False
    if genre and not any(genre.lower() == g.lower() for g in record.genres):
        return False
    if tag and not any(tag.lower() == t.lower() for t in record.tags):
        return False
    if era and record_era(record) != era:
        return False
    return True


def filter_games(
    records: dict[str, GameRecord],
    *,
    text: str | None = None,
    genre: str | None = None,
    tag: str | None = None,
    era: str | None = None,
    limit: int | None = None,
) -> list[tuple[str, GameRecord]]:
    """Filtered (doc_id, record) pairs sorted oldest-first then by title. Pure."""
    hits = [
        (doc_id, rec)
        for doc_id, rec in records.items()
        if matches(rec, text=text, genre=genre, tag=tag, era=era)
    ]
    hits.sort(key=lambda pair: (released_year(pair[1].released) or 0, pair[1].title.lower()))
    if limit is not None:
        hits = hits[:limit]
    return hits


def summarize(hits: list[tuple[str, GameRecord]]) -> dict[str, object]:
    """Counts for the current result set: total, by-genre, by-era (sizing aid for
    conceptual queries -- is the cluster big enough for graded relevance?)."""
    genres: Counter[str] = Counter()
    eras: Counter[str] = Counter()
    for _, rec in hits:
        genres.update(rec.genres)
        eras.update([record_era(rec)])
    by_era = {era: eras[era] for era in ERA_ORDER if eras[era]}
    return {
        "count": len(hits),
        "by_genre": dict(genres.most_common()),
        "by_era": by_era,
    }


def _game_payload(doc_id: str, record: GameRecord) -> dict[str, object]:
    year = released_year(record.released)
    return {
        "id": doc_id,
        "title": record.title,
        "year": year,
        "era": record_era(record),
        "genres": list(record.genres),
        "tags": list(record.tags),
        "ratings": record.ratings_count,
        "doc": render_document(record),
    }


def build_browser_html(records: dict[str, GameRecord]) -> str:
    """Render a self-contained static HTML browser over the corpus. The whole corpus
    is embedded as JSON; filtering is client-side vanilla JS (no server, no deps)."""
    games = [_game_payload(doc_id, rec) for doc_id, rec in records.items()]
    games.sort(key=lambda g: (g["year"] or 0, str(g["title"]).lower()))
    payload = {"games": games, "eras": list(ERA_ORDER)}
    # ensure_ascii keeps the literal ASCII; escaping "<" prevents a "</script>" in any
    # description from breaking out of the embedded data block.
    data_json = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    return _HTML_TEMPLATE.replace("__CORPUS_DATA__", data_json).replace(
        "__CORPUS_SIZE__", str(len(games))
    )


def write_browser_html(records: dict[str, GameRecord], path: Path) -> Path:
    """Write the generated browser to `path` (parents created). Returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_browser_html(records), encoding="utf-8")
    return path


def _print_table(hits: list[tuple[str, GameRecord]]) -> None:
    print(f"{'id':>8}  {'year':>4}  {'title':<40}  {'rat':>6}  genres")
    for doc_id, rec in hits:
        year = released_year(rec.released)
        title = rec.title if len(rec.title) <= 40 else rec.title[:37] + "..."
        print(
            f"{doc_id:>8}  {(year or 0):>4}  {title:<40}  "
            f"{rec.ratings_count:>6}  {', '.join(rec.genres)}"
        )


def _print_summary(hits: list[tuple[str, GameRecord]]) -> None:
    summary = summarize(hits)
    by_era = summary["by_era"]
    assert isinstance(by_era, dict)
    by_genre = summary["by_genre"]
    assert isinstance(by_genre, dict)
    era_str = ", ".join(f"{era} {n}" for era, n in by_era.items()) or "(none)"
    top_genres = ", ".join(f"{g} {n}" for g, n in list(by_genre.items())[:6]) or "(none)"
    print(f"\n{summary['count']} games match.")
    print(f"  by era:   {era_str}")
    print(f"  top genres: {top_genres}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="browse the game corpus while authoring story-track queries"
    )
    parser.add_argument("--text", help="case-insensitive substring over title/desc/tags/genres")
    parser.add_argument("--genre", help="filter to a genre (case-insensitive)")
    parser.add_argument("--tag", help="filter to a tag (case-insensitive)")
    parser.add_argument("--era", help=f"filter to an era stratum {ERA_ORDER}")
    parser.add_argument("--limit", type=int, help="cap rows printed in the text table")
    parser.add_argument("--full", metavar="ID", help="print one game's full rendered doc and exit")
    parser.add_argument("--html", action="store_true", help="generate the GUI browser HTML file")
    parser.add_argument("--open", action="store_true", help="with --html, open it in a browser")
    args = parser.parse_args(argv)

    records = load_game_records()

    if args.full:
        record = records.get(args.full)
        if record is None:
            print(f"no game with id {args.full!r} in the corpus")
            return 1
        print(render_document(record))
        return 0

    if args.html:
        path = write_browser_html(records, CACHE_DIR / "corpus_browser.html")
        print(f"wrote {path} ({len(records)} games)")
        print(f"open it: {path.as_uri()}")
        if args.open:
            webbrowser.open(path.as_uri())
        return 0

    hits = filter_games(
        records,
        text=args.text,
        genre=args.genre,
        tag=args.tag,
        era=args.era,
        limit=args.limit,
    )
    _print_table(hits)
    _print_summary(hits)
    return 0


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corpus browser -- game-retrieval-bench</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         margin: 0; padding: 20px; max-width: 1100px; margin: 0 auto;
         color: #1a1a1a; background: #fbfbfa; }
  @media (prefers-color-scheme: dark) {
    body { color: #e6e6e6; background: #1d1d1f; }
    th { border-color: #444 !important; } td { border-color: #333 !important; }
    tr.row:hover td { background: #2a2a2c !important; }
    tr.detail td { background: #232325 !important; border-color: #444 !important; }
    input, select { background: #2a2a2c; color: #e6e6e6; border-color: #444; }
    .tag { background: #2d3a4a; color: #cfe2f5; }
  }
  h1 { font-size: 18px; font-weight: 500; margin: 0 0 4px; }
  .sub { color: #888; font-size: 13px; margin: 0 0 16px; }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
  .controls input[type=text] { flex: 1; min-width: 220px; padding: 8px 10px; font-size: 14px;
    border: 1px solid #ccc; border-radius: 8px; }
  .controls select { padding: 8px; font-size: 13px; border: 1px solid #ccc; border-radius: 8px; }
  .count { font-size: 13px; color: #555; margin-bottom: 6px; }
  @media (prefers-color-scheme: dark) { .count { color: #aaa; } .sub { color: #999; } }
  .count b { color: inherit; font-weight: 600; }
  .breakdown { font-size: 12px; color: #888; margin-bottom: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; font-weight: 500; color: #888; font-size: 12px; padding: 6px 8px;
    border-bottom: 1px solid #ddd; position: sticky; top: 0; background: inherit; }
  td { padding: 7px 8px; border-bottom: 1px solid #eee; vertical-align: top; }
  tr.row { cursor: pointer; }
  tr.row:hover td { background: #f0f0ee; }
  .yr { width: 54px; color: #999; }
  .title { font-weight: 500; }
  .genres { width: 170px; color: #777; }
  .rt { width: 80px; text-align: right; color: #999; }
  .chev { width: 22px; text-align: center; color: #aaa; }
  tr.detail td { background: #f6f6f4; }
  .doc { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px;
    line-height: 1.6; white-space: pre-wrap; }
  .tag { display: inline-block; background: #e7f0fa; color: #1c4e80; font-size: 11px;
    padding: 1px 8px; border-radius: 8px; margin: 3px 4px 0 0; }
  .empty { color: #999; padding: 20px 8px; }
</style>
</head>
<body>
<h1>Corpus browser</h1>
<p class="sub">__CORPUS_SIZE__ games. Filtering runs locally in your browser;
nothing leaves this file.</p>
<div class="controls">
  <input type="text" id="q" placeholder="Search title, description, tags, genres...">
  <select id="genre"></select>
  <select id="era"></select>
  <select id="tag"></select>
</div>
<div class="count" id="count"></div>
<div class="breakdown" id="breakdown"></div>
<table>
  <thead><tr><th class="yr">Year</th><th>Title</th><th class="genres">Genres</th>
    <th class="rt">Ratings</th><th class="chev"></th></tr></thead>
  <tbody id="body"></tbody>
</table>
<script type="application/json" id="corpus-data">__CORPUS_DATA__</script>
<script>
(function(){
  var DATA = JSON.parse(document.getElementById("corpus-data").textContent);
  var GAMES = DATA.games, ERAS = DATA.eras, ROW_CAP = 400, open = {};
  var q = document.getElementById("q"), gsel = document.getElementById("genre"),
      esel = document.getElementById("era"), tsel = document.getElementById("tag"),
      body = document.getElementById("body"), countEl = document.getElementById("count"),
      breakdownEl = document.getElementById("breakdown");

  function uniqSorted(key){
    var s = {}; GAMES.forEach(function(g){ g[key].forEach(function(v){ s[v] = (s[v]||0)+1; }); });
    return Object.keys(s).sort(function(a,b){ return a.toLowerCase() < b.toLowerCase() ? -1 : 1; });
  }
  function addOptions(sel, label, values){
    var o = document.createElement("option");
    o.value = ""; o.textContent = label; sel.appendChild(o);
    values.forEach(function(v){ var x = document.createElement("option");
      x.value = v; x.textContent = v; sel.appendChild(x); });
  }
  addOptions(gsel, "(any genre)", uniqSorted("genres"));
  addOptions(esel, "(any era)", ERAS);
  addOptions(tsel, "(any tag)", uniqSorted("tags"));

  function hay(g){ return (g.title + " " + g.doc + " " + g.tags.join(" ") + " "
      + g.genres.join(" ")).toLowerCase(); }
  function passes(g){
    var t = q.value.trim().toLowerCase();
    if(t && hay(g).indexOf(t) < 0) return false;
    if(gsel.value && g.genres.indexOf(gsel.value) < 0) return false;
    if(esel.value && g.era !== esel.value) return false;
    if(tsel.value && g.tags.indexOf(tsel.value) < 0) return false;
    return true;
  }
  function esc(s){ return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }

  function render(){
    var rows = GAMES.filter(passes);
    var eraCounts = {}, genreCounts = {};
    rows.forEach(function(g){
      eraCounts[g.era] = (eraCounts[g.era]||0) + 1;
      g.genres.forEach(function(gn){ genreCounts[gn] = (genreCounts[gn]||0) + 1; });
    });
    countEl.innerHTML = "<b>" + rows.length + "</b> of " + GAMES.length + " games match";
    var eraStr = ERAS.filter(function(e){ return eraCounts[e]; })
      .map(function(e){ return e + " " + eraCounts[e]; }).join("  |  ");
    var topGenres = Object.keys(genreCounts)
      .sort(function(a,b){ return genreCounts[b]-genreCounts[a]; })
      .slice(0,6).map(function(gn){ return gn + " " + genreCounts[gn]; }).join(", ");
    breakdownEl.textContent = rows.length
      ? "by era: " + eraStr + "      top genres: " + topGenres : "";

    body.innerHTML = "";
    if(!rows.length){
      body.innerHTML = '<tr><td colspan="5" class="empty">No games match these filters.</td></tr>';
      return;
    }
    rows.slice(0, ROW_CAP).forEach(function(g){
      var tr = document.createElement("tr"); tr.className = "row";
      tr.innerHTML = '<td class="yr">' + (g.year||"--") + '</td><td class="title">' + esc(g.title)
        + '</td><td class="genres">' + esc(g.genres.join(", ")) + '</td><td class="rt">'
        + g.ratings.toLocaleString() + '</td><td class="chev">'
        + (open[g.id] ? "&#9662;" : "&#9656;") + '</td>';
      tr.onclick = function(){ open[g.id] = !open[g.id]; render(); };
      body.appendChild(tr);
      if(open[g.id]){
        var dr = document.createElement("tr"); dr.className = "detail";
        var tagHtml = g.tags
          .map(function(t){ return '<span class="tag">' + esc(t) + '</span>'; }).join("");
        dr.innerHTML = '<td colspan="5"><div class="doc">' + esc(g.doc) + '</div><div>'
          + tagHtml + '</div></td>';
        body.appendChild(dr);
      }
    });
    if(rows.length > ROW_CAP){
      var note = document.createElement("tr");
      note.innerHTML = '<td colspan="5" class="empty">Showing first ' + ROW_CAP + ' of '
        + rows.length + ' matches -- narrow the filters to see the rest.</td>';
      body.appendChild(note);
    }
  }
  q.addEventListener("input", render);
  [gsel, esel, tsel].forEach(function(s){ s.addEventListener("change", render); });
  render();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
