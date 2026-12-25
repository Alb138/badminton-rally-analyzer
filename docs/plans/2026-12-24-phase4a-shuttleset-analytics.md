# Phase 4a: ShuttleSet Analytics: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A results page, `docs/results/shuttleset_analysis.md`, answering six questions about professional singles from ShuttleSet's hand labels, each with a chart or table, its sample size and a 95% interval from resampling whole matches.

**Architecture:** A new `badminton_analyzer.analytics` package, made of five modules:
- `tables.py` turns the raw labels into a stroke table and a rally table.
- `resample.py` holds the match bootstrap.
- `questions.py` answers questions 1–4.
- `players.py` answers questions 5–6.
- `charts.py` draws the PNGs.

`scripts/shuttleset_analysis.py` runs them all and writes the page between the results markers (`tracking.report.write_results`). The written conclusions are kept outside the markers.

**Tech Stack:** pandas, numpy, matplotlib (Agg backend), OpenCV (court homography via `court.py`), pyyaml; pytest.

**Spec:** `docs/specs/2026-12-24-phase4-shuttleset-analytics-design.md` (parent: `docs/specs/2026-11-15-badminton-analyzer-design.md`)

## Global Constraints

- **Data:** paths from `configs/data.yaml` (`shuttleset.root`, `shuttleset.match_csv`, `shuttleset.class_map`). `homography.csv` sits next to `match.csv`. Use all 44 matches, including the two in `configs/shuttleset_excluded.yaml`.
- **Shot types:** `MERGED_CLASSES` from `data/shuttleset.py`, in that order. Raw types mapped to `_exclude` become `"unknown"` and are left out of shot-type breakdowns. A raw type missing from the class map raises an error.
- **Events:** `"MS"` / `"WS"` from `configs/shuttleset_players.yaml`, which covers all 27 players. Questions 1–4 report each event. Questions 5–6 use `"MS"` only. The question 6 players are exactly `"Viktor AXELSEN"` and `"CHOU Tien Chen"`.
- **Resampling:** whole matches, with replacement; `N_DRAWS = 2000`, `SEED = 0`; 95% percentile interval.
- **Pressure:** "late and close" means, on the score *before* the rally, both players have ≥ 17 and the gap is ≤ 2.
- **Length bins:** `1-3`, `4-6`, `7-12`, `13+` strokes.
- **Wording:** an interval that spans zero is reported as "no clear difference". No causal wording.
- **Laptop only:** no Kaggle, no downloads. Run the tests in two halves (the commands in `docs/training.md` / the ledger). New test files run in the second half.
- **Attribution:** commits use the user's identity only, with no AI credit anywhere. No Kaggle username in the repo.

## Review Focus

1. **A rally whose score doesn't go up by exactly one point** (label slips, a missing rally). The rally winner falls back to `getpoint_player`, then to `None`. It is never guessed, and a `None` winner rally is left out of win rates. Test: Task 1 `test_a_score_jump_falls_back_to_getpoint_then_none`.
2. **Strokes with no landing or player position** (about 3%). These positions become NaN in metres, are never placed at (0, 0), and are dropped from landing maps. Tests: Task 1 `test_missing_pixel_positions_stay_missing_in_metres`, Task 4 `test_landings_drop_strokes_without_a_landing`.
3. **A filter that leaves no matches,** such as an opponent list with no shared opponents. The result is an empty frame, or NaN estimates, not a crash. The charts draw an empty panel with a note. Tests: Task 2 `test_empty_denominator_gives_nan_not_an_error`, Task 4 `test_shot_mix_with_no_matching_matches_is_empty`, Task 5 `test_landing_map_with_no_points_still_writes_a_png`.
4. **A ShuttleSet shot type missing from the class map.** It raises an error naming the type, rather than turning it into "unknown" silently. Test: Task 1 `test_a_raw_type_missing_from_the_class_map_raises`.
5. **Re-running the script after the conclusions are written.** Text outside the markers survives, and the numbers inside are replaced. Test: Task 6 `test_rerunning_keeps_the_written_conclusions`.

---

### Task 1: Stroke and rally tables

**Files:**
- Create: `configs/shuttleset_players.yaml`, with all 27 names from `match.csv` mapped to their event. The women (`WS`) are An Se Young, Busanan ONGBAMRUNGPHAN, Carolina MARIN, Evgeniya KOSETSKAYA, Mia BLICHFELDT, Michelle LI, Neslihan YIGIT, PUSARLA V. Sindhu, Pornpawee CHOCHUWONG, Ratchanok INTANON and Supanida KATETHONG. The other 16 players are `MS`.
- Create: `src/badminton_analyzer/analytics/__init__.py` (empty), `src/badminton_analyzer/analytics/tables.py`
- Create: `tests/analytics_data.py` (builders shared by the analytics tests), `tests/test_analytics_tables.py`

**Interfaces:**
- Consumes: `data.shuttleset.load_shot_class_map`, `MERGED_CLASSES`, `EXCLUDE`; `hit_eval.calibration_from_corners(row, width, height)` (the corners are at 1280×720); `court.image_to_court(cal, pts)`.
- Produces (in `tables.py`):
  - **Constants:**
    - `ENDINGS = ("winner", "out", "net", "short", "other")`
    - `ERRORS = ("out", "net", "short")`
    - `LOSE_REASON_ENDING`, which maps 對手落地致勝→winner, 出界→out, 掛網→net, 未過網→short, and 落點判斷失誤 / 對手落地判斷失誤 / 犯規→other
    - `SERVE_KIND = {"發短球": "short", "發長球": "long"}` (any other type → `"unknown"`)
  - `load_events(path: Path) -> dict[str, str]`: raises `ValueError` if a value isn't `MS` or `WS`.
  - `build_strokes(raw: pd.DataFrame, matches: pd.DataFrame, homography: pd.DataFrame, class_map: dict[str, str], events: dict[str, str]) -> pd.DataFrame`. The inputs:
    - `raw` is the output of `load_shuttleset_strokes`.
    - `matches` is `match.csv`.
    - `homography` is `homography.csv`. Both are keyed by their `video` column.

    It returns one row per stroke, sorted by `match_id, set_id, rally, stroke`, with these columns:
    - `match_id, set_id, rally` (int) and `stroke` (int, from `ball_round`)
    - `side` (`A`/`B`), `hitter`, `opponent`, `event`
    - `raw_type`, `shot`, `backhand` (bool)
    - `land_x, land_y, hitter_x, hitter_y`, in metres (NaN where missing)
    - `score_a, score_b` (int), `lose_reason`, `getpoint`
    - `last` (bool)

    Side A is `matches.winner` and side B is `matches.loser`. Raises `ValueError` naming any player missing from `events`, or any match missing from `homography`.
  - `build_rallies(strokes: pd.DataFrame) -> pd.DataFrame`. One row per rally, sorted, with these columns:
    - `match_id, set_id, rally, event, match_winner, match_loser`
    - `server, receiver`: the hitter of the lowest `stroke`, and that stroke's opponent
    - `winner`: a name, or `None`
    - `score_a_before, score_b_before`: the previous rally's after-score in the same set, or 0, 0 for the first rally
    - `length`: the number of strokes
    - `ending`: one of `ENDINGS`, or `"unknown"`
    - `ending_issue`: `""`, `"missing"` or `"conflict"`
    - `ender`: who hit the last stroke
    - `last_shot`, `serve_kind`

    The rules for `winner` and `ending`:
    - **Winner:** the side whose score went up by exactly 1 while the other stayed the same. Failing that, `getpoint`. Failing that, `None`.
    - **Missing:** no `lose_reason` on the last stroke → `ending="unknown"`, issue `"missing"`.
    - **Conflict:** the ending is `winner` but `ender != winner`, or the ending is in `ERRORS` but `ender == winner`, or `winner is None` → `ending="unknown"`, issue `"conflict"`.
- **Test builders (`tests/analytics_data.py`):**
  - `CORNERS_PX`: a homography row whose corners make 1 px = 1 cm: upleft (0, 0), upright (610, 0), downright (610, 1340), downleft (0, 1340).
  - `raw_rally(match, set_id, rally, hitters: str, score_after: tuple[int, int], lose_reason=None, getpoint=None, types=None, landing_px=(305, 335), location_px=(305, 1000)) -> list[dict]`: one raw stroke row per letter of `hitters`, for example `"ABA"`.
  - `raw_frame(rallies: list[list[dict]]) -> pd.DataFrame`, `matches_frame(...)`, `homography_frame(match_ids)`.
  - `rally_rows(**columns) -> pd.DataFrame`: a rally table with defaults for every `build_rallies` column, so the question tests can set only what they need.

- [ ] **Step 1: Write the failing tests** in `tests/test_analytics_tables.py`:
  - `test_strokes_map_sides_to_names_events_and_court_metres`: side A → the match winner, `opponent` is the other player, and `event` comes from the map. A landing pixel of (305, 335) becomes (3.05, 3.35) m, `last` is True only on each rally's final stroke, and 未知球種 → `shot == "unknown"`.
  - `test_missing_pixel_positions_stay_missing_in_metres`: NaN `landing_x` → NaN `land_x` and `land_y`.
  - `test_a_raw_type_missing_from_the_class_map_raises`: the message contains the type.
  - `test_a_player_missing_from_the_events_raises`
  - `test_rally_winner_comes_from_the_score_change_even_without_getpoint`
  - `test_a_score_jump_falls_back_to_getpoint_then_none`: the after-score goes 1-0 → 3-0, so the winner comes from `getpoint` when it is present, and is `None` otherwise.
  - `test_score_before_the_first_rally_of_a_set_is_zero`
  - `test_endings_that_contradict_the_point_winner_are_unknown_and_flagged`: the ending is 出界 (out), but the last hitter won the point → `ending == "unknown"`, `ending_issue == "conflict"`.
  - `test_missing_end_reason_is_unknown_and_flagged_missing`
  - `test_server_is_the_first_hitter_and_serve_kind_comes_from_the_raw_type`: 發短球 → short, 發長球 → long, 未知球種 → unknown.

- [ ] **Step 2: Run** `uv run pytest -q tests/test_analytics_tables.py`. Expected: FAIL (`ModuleNotFoundError: badminton_analyzer.analytics`).
- [ ] **Step 3: Implement** `configs/shuttleset_players.yaml` and `tables.py`. Convert positions per match with one calibration, built from that match's corners at 1280×720. Map shot types with the class map's own check for unmapped types (`apply_class_map`'s rule, without dropping `_exclude` rows).
- [ ] **Step 4: Run** the same command. Expected: 10 passed.
- [ ] **Step 5: Check on the real labels** with a one-off command (not committed). It should show 44 matches, 36,484 strokes and 3,683 rallies; 33 MS and 11 WS matches; about 176 `missing` and about 20 `conflict`; and fewer than 1% of rallies with `winner is None`.
- [ ] **Step 6: Commit** `feat: stroke and rally tables from ShuttleSet's labels`.

### Task 2: Match bootstrap

**Files:**
- Create: `src/badminton_analyzer/analytics/resample.py`, `tests/test_analytics_resample.py`

**Interfaces:**
- Produces:
  - `N_DRAWS = 2000`, `SEED = 0`, `LEVEL = 0.95`
  - `@dataclass(frozen=True) class Estimate: value: float; low: float; high: float`
  - `match_weights(n_matches: int, n_draws: int = N_DRAWS, seed: int = SEED) -> np.ndarray`: shape `(n_draws, n_matches)`. These are multinomial counts, and each row sums to `n_matches`.
  - `estimate(stat: Callable[[np.ndarray], np.ndarray], n_matches: int, n_draws=N_DRAWS, seed=SEED, level=LEVEL) -> Estimate`:
    - `stat` maps a weights matrix `(k, M)` to `(k,)` values.
    - `value = stat(np.ones((1, M)))[0]`; low and high are the `nanpercentile`s of `stat(match_weights(M))`.
    - `M == 0` → `Estimate(nan, nan, nan)`.
  - `ratio(num: np.ndarray, den: np.ndarray) -> Callable`: weighted sum of `num` / weighted sum of `den`, NaN where the denominator is 0.
  - `ratio_diff(num1, den1, num2, den2) -> Callable`
  - `paired_mean(values: np.ndarray) -> Callable`: the weighted mean over matches.
  - `by_match(values: pd.Series, match: pd.Series, match_ids: Sequence[str]) -> np.ndarray`: per-match sums aligned to `match_ids`, 0 where a match has no rows.

- [ ] **Step 1: Write the failing tests:**
  - `test_weights_resample_whole_matches`: the shape is right, every row sums to M, and the same seed gives the same matrix.
  - `test_value_is_a_ratio_of_totals_not_a_mean_of_ratios`: num [1, 1], den [2, 8] → value 0.2.
  - `test_identical_matches_give_a_zero_width_interval`
  - `test_interval_widens_when_matches_disagree`: num [0, 10], den [10, 10] → low < 0.5 < high.
  - `test_empty_denominator_gives_nan_not_an_error`, including `M == 0`.
  - `test_by_match_aligns_and_fills_missing_matches_with_zero`
- [ ] **Step 2: Run** `uv run pytest -q tests/test_analytics_resample.py`. Expected: FAIL (import error).
- [ ] **Step 3: Implement** with `np.random.default_rng(seed).multinomial(M, [1/M]*M, size=n_draws)`. Silence divide warnings with `np.errstate`.
- [ ] **Step 4: Run** the same command. Expected: 6 passed.
- [ ] **Step 5: Commit** `feat: bootstrap that resamples whole matches`.

### Task 3: Questions 1–4

**Files:**
- Create: `src/badminton_analyzer/analytics/questions.py`, `tests/test_analytics_questions.py`

**Interfaces:**
- Consumes: Task 1's tables and constants; Task 2's `estimate`, `ratio`, `ratio_diff`, `by_match`.
- Produces. Every interval resamples the matches of the event it reports. Event order is `MS`, then `WS`.
  - `LENGTH_BINS = (("1-3", 1, 3), ("4-6", 4, 6), ("7-12", 7, 12), ("13+", 13, None))`, `PRESSURE_MIN_SCORE = 17`, `PRESSURE_MAX_GAP = 2`
  - `rally_endings(rallies) -> DataFrame[event, ending, share, low, high, rallies]`: known endings only; one row per ending in `ENDINGS` order. The shares for each event sum to 1. `rallies` is the number of known-ending rallies in the event.
  - `ending_by_shot(rallies) -> DataFrame[event, last_shot, winner, error, other, rallies]`: counts. `last_shot == "unknown"` is dropped.
  - `shot_risk_reward(strokes, rallies) -> DataFrame[event, shot, strokes, win, win_low, win_high, err, err_low, err_high]`. The rules:
    - Only strokes from known-ending rallies whose `shot != "unknown"` count.
    - `win`: the stroke is `last` and the rally's `ending == "winner"`.
    - `err`: the stroke is `last` and the rally's ending is in `ERRORS`.
    - Shots in `MERGED_CLASSES` order.
  - `serve_advantage(rallies) -> DataFrame[event, length, server_win, low, high, rallies]`: `length` is `"all"`, then each bin label. Rallies with `winner is None` are dropped.
  - `serve_kinds(rallies) -> DataFrame[event, serve_kind, share, server_win, low, high, rallies]`: kinds in the order short, long, unknown. `low` and `high` belong to `server_win`.
  - `is_late_close(rallies) -> pd.Series[bool]`
  - `pressure(rallies) -> DataFrame[event, measure, late_close, other, diff, low, high, late_close_rallies, other_rallies]`. The `measure`s:
    - `"error_share"`: known-ending rallies whose ending is in `ERRORS`.
    - `"mean_length"`: all rallies.

    `diff` is late_close − other, and `low` and `high` belong to `diff`.

- [ ] **Step 1: Write the failing tests.** Build the rally tables with `rally_rows`, and use two matches per event so the intervals can be computed.
  - `test_rally_endings_shares_by_event_ignore_unknown_endings`: MS has endings winner, out, net and unknown, so each known ending is 1/3 and `rallies == 3`. WS is reported separately.
  - `test_ending_by_shot_counts_winners_errors_and_others`
  - `test_shot_risk_reward_counts_only_the_rally_ending_stroke`: 4 smashes, one of them last in a winner rally and one last in an out rally → win 0.25, err 0.25. A smash in an unknown-ending rally isn't in `strokes`.
  - `test_serve_advantage_by_length_bin`: lengths 2 (server wins), 5 (receiver wins), 15 (server wins) and a `None` winner → "all" is 2/3, "1-3" is 1, "4-6" is 0, "13+" is 1, and "7-12" has 0 rallies and NaN.
  - `test_serve_kinds_share_and_server_win`
  - `test_pressure_uses_the_score_before_the_rally`:
    - (17, 18) and (19, 19) are late-close.
    - (16, 20) is not: the lower score is 16.
    - (20, 17) is not: the gap is 3.
    - The `error_share` diff equals the hand-computed value.
- [ ] **Step 2: Run** `uv run pytest -q tests/test_analytics_questions.py`. Expected: FAIL (import error).
- [ ] **Step 3: Implement** each function as per-match counts → `by_match` → `estimate(ratio(...))`.
- [ ] **Step 4: Run** the same command. Expected: 6 passed.
- [ ] **Step 5: Commit** `feat: rally endings, shot risk and reward, serve and pressure questions`.

### Task 4: Questions 5–6

**Files:**
- Create: `src/badminton_analyzer/analytics/players.py`, `tests/test_analytics_players.py`

**Interfaces:**
- Consumes: Tasks 1–3 (`ERRORS`, `estimate`, `ratio`, `paired_mean`, `by_match`); `court.COURT_WIDTH_M`, `COURT_LENGTH_M`, `NET_Y_M`.
- Produces:
  - `margin_split(rallies, event="MS") -> tuple[pd.DataFrame, Estimate]`:
    - The frame has one row per match: `match_id, match_winner, match_loser, winner_winners, loser_winners, winner_errors, loser_errors, from_winners, from_errors, margin`.
    - It counts known endings only. A player's winners are rallies where `ending == "winner"` and `ender == player`; their errors are rallies whose ending is in `ERRORS` and `ender == player`.
    - `from_winners = winner_winners - loser_winners`, `from_errors = loser_errors - winner_errors`, `margin = from_winners + from_errors`.
    - The `Estimate` is the total `from_errors` / the total `margin`.
  - `style_gaps(strokes, event="MS") -> DataFrame[measure, winner, loser, diff, low, high, matches]`. The measures:
    - `smash_share` and `net_share`: shares of a player's known-type strokes.
    - `backhand_share`: share of all their strokes.

    Each match gives winner (side A) minus loser (side B). `winner` and `loser` are the pooled shares; `diff` and its interval come from `paired_mean`.
  - `shared_opponents(matches: pd.DataFrame, a: str, b: str) -> list[str]`: sorted, and never includes `a` or `b`.
  - `shot_mix(strokes, players: Sequence[str], opponents: Sequence[str] | None = None) -> DataFrame[player, shot, share, low, high, strokes]`: resamples within each player's own matches. It counts only the player's strokes and leaves out unknown shot types.
  - `point_sources(rallies, players, opponents=None) -> DataFrame[player, source, share, low, high, rallies]`:
    - The sources, in this order: `"won: own winner"`, `"won: opponent error"`, `"lost: own error"`, `"lost: opponent winner"`.
    - It covers known endings, `"other"` left out, of rallies in that player's matches.
    - The shares for each player sum to 1.
  - `landings(strokes, player, opponents=None) -> DataFrame[x, y]`:
    - It covers the player's strokes, serves excluded, that have a landing position.
    - Each landing is rotated to the hitter's view. The hitter is near if `hitter_y > NET_Y_M`, or, when `hitter_y` is NaN, if `land_y < NET_Y_M`.
    - A far-side hitter's landings are rotated: `x → COURT_WIDTH_M - x` and `y → COURT_LENGTH_M - y`.

- [ ] **Step 1: Write the failing tests:**
  - `test_margin_split_attributes_the_margin_to_winners_and_errors`:
    - The winner hits 5 winners and makes 2 errors; the loser hits 3 winners and makes 6 errors.
    - So `from_winners` is 2, `from_errors` is 4, the margin is 6, and `Estimate.value` is 4/6.
  - `test_style_gaps_are_winner_minus_loser_per_match`
  - `test_shared_opponents_leaves_out_the_two_players`
  - `test_shot_mix_resamples_within_each_players_matches_and_filters_opponents`
  - `test_shot_mix_with_no_matching_matches_is_empty`
  - `test_point_sources_sum_to_one_per_player`
  - `test_landings_are_rotated_to_the_hitters_view`:
    - A far hitter (`hitter_y` = 2) landing at (1.0, 10.0) → (5.1, 3.4).
    - A near hitter landing at (1.0, 3.0) is unchanged.
    - With NaN `hitter_y` and `land_y` = 10 → rotated.
  - `test_landings_drop_strokes_without_a_landing`
- [ ] **Step 2: Run** `uv run pytest -q tests/test_analytics_players.py`. Expected: FAIL (import error).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: 8 passed.
- [ ] **Step 5: Commit** `feat: how match winners win, and the Axelsen and Chou Tien Chen profiles`.

### Task 5: Charts

**Files:**
- Create: `src/badminton_analyzer/analytics/charts.py`, `tests/test_analytics_charts.py`
- Modify: `pyproject.toml` (add `"matplotlib>=3.8"` to `dependencies`)

**Interfaces:**
- Consumes: the frames from Tasks 3–4.
- Produces. Each function saves one PNG at 150 dpi and returns `out`. The module calls `matplotlib.use("Agg")`.
  - `plot_endings(df, out: Path) -> Path`: stacked horizontal bars, one per event.
  - `plot_risk_reward(df, out) -> Path`: an MS panel and a WS panel, x = `err` and y = `win` with interval error bars, each dot labelled with its shot.
  - `plot_serve_advantage(df, out) -> Path`: server win rate by length bin with intervals and a 50% line; one line per event.
  - `plot_margin(per_match, out) -> Path`: one bar per match, split into `from_winners` and `from_errors`, sorted by margin.
  - `plot_shot_mix(df, out) -> Path`: grouped bars for the two players, with intervals.
  - `plot_landings(points: dict[str, pd.DataFrame], out) -> Path`: one half-court density panel per player, with court lines from `court.py`'s dimensions. A panel with no points shows "no data".
  - `draw_half_court(ax) -> None`
- **Styling:** read the dataviz skill before writing any chart code. Each category keeps one colour across all charts. Axes are labelled with units, and no chart relies on colour alone.

- [ ] **Step 1: Write the failing tests:**
  - `test_each_chart_writes_a_png`: parametrised over the six functions, each with a small frame built like Tasks 3–4's outputs. Each file exists and `imageio` reads it with height and width > 100.
  - `test_landing_map_with_no_points_still_writes_a_png`
- [ ] **Step 2: Run** `uv run pytest -q tests/test_analytics_charts.py`. Expected: FAIL (import error).
- [ ] **Step 3: Implement**, then run `uv sync` so matplotlib is a direct dependency. It's already installed, so nothing is downloaded.
- [ ] **Step 4: Run** the same command. Expected: 7 passed.
- [ ] **Step 5: Commit** `feat: charts for the ShuttleSet analysis`.

### Task 6: The page, the real run and the findings

**Files:**
- Create: `scripts/shuttleset_analysis.py`, `tests/test_shuttleset_analysis_script.py`
- Create (generated, committed): `docs/results/shuttleset_analysis.md`, `docs/results/shuttleset_analysis/*.png`
- Modify: `README.md` (a "What the labels show" section after the hit detection results, linking the page)

**Interfaces:**
- Consumes: everything above; `tracking.report.write_results`, `START`, `END`.
- Produces:
  - `scripts/shuttleset_analysis.py [--data configs/data.yaml] [--players configs/shuttleset_players.yaml] [--out docs/results/shuttleset_analysis.md] [--charts docs/results/shuttleset_analysis]`.
  - `render(strokes, rallies, matches, charts_rel: str) -> str`: the markdown block written between the markers. It holds:
    - a **Data** section: matches per event, rallies, strokes, and the rallies left out of the ending questions (missing and conflict), counted separately;
    - one section per question, each with its chart link, a table of values with intervals, and its sample size;
    - for question 6, the shot mix and point sources twice: over all of each player's matches, and over only the matches against `shared_opponents` (named on the page);
    - a provenance line: ShuttleSet commit `fa30834`, the code commit (`git rev-parse --short HEAD`) and the date.

  Percentages are shown to 1 decimal place, with intervals as `[low, high]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_script_writes_the_page_and_charts`: build a small ShuttleSet folder with the Task 1 builders (2 MS and 2 WS matches, using players from the real players file), and point `--data` at a temporary `data.yaml`. Run the script by subprocess. Expect the page, with its markers and a "Data" section, and all six PNGs.
  - `test_rerunning_keeps_the_written_conclusions`: add a paragraph after `END`, rerun, and the paragraph is still there exactly once.
- [ ] **Step 2: Run** `uv run pytest -q tests/test_shuttleset_analysis_script.py`. Expected: FAIL (the script doesn't exist).
- [ ] **Step 3: Implement** the script.
- [ ] **Step 4: Run** the same command. Expected: 2 passed.
- [ ] **Step 5: Real run:** `uv run python scripts/shuttleset_analysis.py`. Open every PNG and check:
  - the court maps have the net at the top;
  - the intervals are visible;
  - the labels are readable.
- [ ] **Step 6: Recount by hand:** compare question 1's MS and WS ending counts with a direct `lose_reason` count in pandas, and question 5's margin for one match with that match's final set scores. They must agree, apart from the rallies flagged missing or conflict.
- [ ] **Step 7: Write the conclusions** below the markers: two or three sentences per question, following the wording rules, plus a "Limits" list: 44 top-level matches from 2018–2021; women's singles thin (11 matches); positions only at hits; observational data. Add the README section with the two or three clearest findings.
- [ ] **Step 8: Run the full suite in two halves.** Expected: all pass. Then `uvx ruff check --select F src scripts tests` → clean.
- [ ] **Step 9: Commit** `docs: what professional singles looks like in ShuttleSet's labels`, and push `phase-4`.
