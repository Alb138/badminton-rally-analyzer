# Phase 4b: Rally Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every pipeline run draws a one-page `report.png`, and the player positions behind it have a measured error.

**Architecture:** `position_eval.py` runs the pipeline's player detection on the labelled hit frames of the test rallies and scores it. `report.py` draws one figure from the frames table, the shots table and the stats dict. `run_pipeline` writes it, and the app shows it in place of the JSON.

**Tech Stack:** pandas, matplotlib (`Figure` objects, no pyplot state: the app draws from worker threads), OpenCV, Ultralytics YOLOv8-pose, Gradio.

**Spec:** docs/specs/2026-12-25-phase4b-rally-report-design.md

## Global Constraints
- Shots are "found", never the rally's full count.
- Below 90% of frames seen, the distance is marked as probably too low. A player never seen has no distance.
- Accuracy uses the pipeline's own detection (`assign_players` with the config's margins), on the 6 test matches only.
- The far player's back line is at the top of their map, the near player's at the bottom.
- No personal details or account names in the repo; no AI credit in commits.
- 7 GB laptop: never two heavy processes at once.

## Review Focus
1. A clip where one player is never detected: "not seen", no crash, no 0 m.
2. A clip with no shots found, or with every shot type "unknown": an empty timeline that says so; no made-up type.
3. Many shots close together: labels on the timeline don't cover each other.
4. A labelled hit whose two players are labelled on the same side of the net, or have no position: left out of the score and counted.
5. A player standing outside the court lines (allowed by the margins): still on the map.

## Task 1: Position accuracy
**Files:** create `src/badminton_analyzer/position_eval.py`, `scripts/eval_positions.py`, `docs/results/positions.md`; test `tests/test_position_eval.py`.
**Produces:** `labelled_positions(rally, ann_fps, clip_start_s, clip_fps, calibration, width, height) -> DataFrame[frame, side, label_x, label_y]`; `read_frames(video, wanted) -> dict[int, ndarray]`; `evaluate_positions(manifest, clips_root, strokes, homography, pose, cfg, progress) -> DataFrame` (one row per player per labelled hit: match_id, set_id, rally, frame, side, label_x, label_y, x, y); `score_positions(rows) -> dict` (n, seen, median_m, p90_m, within_1m).
- [ ] Failing tests: labels map to metres and sides; same-side and missing labels are dropped; only wanted frames are read; the evaluation returns NaN for an undetected player; the score counts unseen players in `seen` but not in the error; the script writes per-side and per-match tables.
- [ ] Implement, tests pass, commit.
- [ ] Run on the 485 test clips on the laptop GPU; write the page with what the numbers mean; commit.

## Task 2: The report picture
**Files:** create `src/badminton_analyzer/report.py`; modify `analytics/charts.py` (`draw_half_court(ax, near=False)`); test `tests/test_report.py`.
**Produces:** `player_lines(player: dict) -> list[str]`; `stagger(starts, widths) -> list[int]`; `draw_report(frames, shots, stats, out) -> Path`.
- [ ] Failing tests: the wording for well-seen, partly seen and never-seen players; staggered labels never overlap on a level; a report for a normal rally, no shots, no players, and unknown types; no pyplot figure left open.
- [ ] Implement, tests pass, look at a real report, commit.

## Task 3: Pipeline and app
**Files:** modify `pipeline.py` (`PipelineOutputs.report_path`, printed by the CLI), `app.py` (`analyze` returns video, report, stats, status; the raw stats move into a closed accordion); tests `test_pipeline.py`, `test_app.py`.
- [ ] Failing tests, implement, tests pass, commit.
- [ ] Run the app for real on a held-out clip and look at the page.

## Task 4: Docs
**Files:** `README.md` (status, a report example from a held-out rally, position accuracy, outputs), `docs/results/hits.md` untouched.
- [ ] Update, check every number against its page, full suite, `uvx ruff check --select F src scripts tests`, commit, push `phase-4b`.
- [ ] Whole-branch review by a fresh reviewer; fix Critical and Important findings.
