# Match explorer: plan

Spec: `docs/specs/2026-12-27-match-explorer-design.md`. Every task starts with a failing test.

1. **Fair comparison for players who have met.** `analytics/players.py`: `profile_gaps` resamples the union of the two players' matches together when they share one. Test: two players whose only matches are against each other; unchanged result for Axelsen and Chou.
2. **Shared names and colours without matplotlib.** Move them from `analytics/charts.py` to `analytics/style.py`.
3. **Data.** `scripts/build_dashboard_data.py` writes `strokes.parquet`, `rallies.parquet` and `matches.csv`. Tests: the committed files give the analysis page's numbers; every match has a readable title and final score.
4. **Views.** `dashboard/views.py`: landing map, share bars, verdict texts, score lines, winners and errors. Tests on small hand-made tables, including a player with one match and one with no landings.
5. **Page.** `dashboard/app.py`. Tests with Streamlit's own test runner: opens without errors for every player, every match, and a comparison of two players who have met.
6. **Hosting.** `requirements.txt` at the lock's versions (tested), light theme, install in a clean environment without the project's other packages.
7. **Look at it** on a computer and a phone screen, then show the user. The user creates the app on Streamlit; then the README and the video demo link to it.
