# Phase 4a: How Professional Singles Is Won (ShuttleSet Analytics): Design

Parent design: `2026-11-15-badminton-analyzer-design.md` (Phases: 4). This is the first part of Phase 4. The second part, the pipeline's own per-rally report (position heatmaps, distance covered and shot mix for an uploaded clip), gets its own design afterwards and reuses this part's chart code.

## Intent
Answer a few questions about professional singles from ShuttleSet's hand labels, and say how sure each answer is. The page is for recruiters for data analyst and data scientist roles. It shows the analyst half of the project: picking questions, checking the data, answering with evidence and stating the limits. The rest of the repo mostly shows model building.

The labels are used rather than the pipeline's detections because they are complete and checked by people. The pipeline finds only 58% of hits (`docs/results/hits.md`), which would bias every count.

The user handed the design to the builder ("Do whatever you wish"). Every choice below is the builder's call.

## Goals
- **One results page,** `docs/results/shuttleset_analysis.md`. It answers six questions. Each gets one chart (or a small table), the sample it rests on, and a two- or three-sentence conclusion.
- **Reproducible:** one script regenerates every number and chart from the raw labels. Tests cover the calculations on small hand-made tables.
- **Honest uncertainty:** each headline number comes with a 95% interval from resampling whole matches.

## The six questions
1. **How do rallies end?** The share ending in a winner, out, in the net, short of the net, or other, for men's and women's singles separately. Also which shot types end rallies.
2. **Which shots carry the most risk and reward?** For each of the 8 merged shot types, the share of those shots that win the rally outright, against the share that lose it through the hitter's own error. Shown as one scatter of reward against risk.
3. **Does serving help?** Under rally-point scoring the server is whoever won the previous rally. Report the server's rally win rate overall and by rally length, plus the short and long serve split and the win rate after each.
4. **Do errors rise under pressure?** Compare the share of rallies ending in an error, and rally length, on late close points (both players on 17 or more and at most 2 apart before the rally) against all other points.
5. **How do match winners win?** A player's points come from their own winners plus their opponent's errors. So "winners hit more winners and make fewer errors" is circular and is not asked. Instead, the winner's point margin in each match is split into the part from winners and the part from fewer errors, which shows whether professional singles is won by attacking or by not missing. Style measures that aren't outcomes are also compared between match winner and loser, as paired per-match differences: share of smashes, share of net shots, share of backhands. (Average rally length was the first idea for the third measure, but both players in a match share the same rallies, so it can't differ between them.) Serves are left out of these shares: the winner of a rally serves next, so match winners serve more.
6. **Axelsen vs Chou Tien Chen.** These are the only two players with 11 matches each. Compare their shot mix, where their shots land, and how they win and lose points. Axelsen won 8 of his 11 matches and Chou 4. They never played each other but share 5 opponents (Antonsen, Chen Long, Christie, Momota, Ng Ka Long). The comparison is also run on just the matches against those shared opponents, to check it isn't driven by who each happened to play.

## Non-goals
- The pipeline's per-rally report (Phase 4b, its own design).
- An interactive explorer. That goes in the Phase 5 app and can reuse this part's functions.
- Doubles, prediction models, and next-shot modelling.

## Anti-goals
- **Circular findings**, such as "the player who won hit more winners" when winners are how points are scored.
- **Causal wording for observational data.** For example, "players who serve short win more", not "serving short wins more".
- **Claims from thin samples.** No claim is made about a single player with fewer than 5 matches. Every figure states how many rallies or matches it rests on.
- **Treating strokes or rallies as independent.** Intervals resample whole matches, because rallies in one match share players and conditions.
- **Mixing men's and women's singles** in any comparison where they could differ. Questions 1 to 4 report both. Questions 5 and 6 use men's singles only, since there are only 11 women's matches.
- **Mis-oriented court maps.** Every landing map is drawn from the hitter's point of view.

## Constraints
- **Data:** ShuttleSet labels in `data/raw/shuttleset/set` (`configs/data.yaml`): 44 matches (33 men's, 11 women's), 27 players, 3,683 rallies, 36,484 strokes, 2018–2021. The same commit (fa30834, last changed 2023-08-06) is the one the Kaggle runs pin.
- **Laptop only:** the data is a few MB, so no Kaggle time and no downloads are needed. Charts use matplotlib, which is already installed (an Ultralytics dependency); it becomes a direct dependency.
- **All 44 matches are used,** including the two Sudirman Cup 2019 matches left out of shot training. They were excluded because the YouTube video didn't line up with the labels, which doesn't affect label-only analysis.

## What the data says about itself (checked 2026-12-24)
- **Player A is always the match winner** (44 of 44 matches), so A and B map to `match.csv`'s `winner` and `loser`. A player's event, men's or women's singles, comes from a short hand-written list of the 27 players.
- **The score columns** `roundscore_A` and `roundscore_B` on a rally's last stroke hold the score after that rally. A rally's winner is the side whose score went up. This is also used when `getpoint_player` is missing (175 rallies).
- **Rally endings:** `lose_reason` on a rally's last stroke. In 99.4% of rallies it agrees with who got the point: the last hitter wins on a winner and loses on out, net or short of the net. The rallies that disagree (about 20) and the rallies with no reason (176) are left out of the ending questions and counted on the page.
- **The `server` column is not the server:** 1 marks the serve, 3 the last stroke and 2 the strokes in between. The server is the hitter of `ball_round` 1.
- **Positions:** landing and player positions are pixels at 1280×720. Each match's four court corners in `homography.csv` give the conversion to court metres (`hit_eval.calibration_from_corners`). Checked: 98% of "out" endings land outside the singles lines and 99% of winners land inside. `hit_x` and `hit_y` are where the shuttle was in the air, so they are not converted.
- **Shot types:** the 8 merged classes from `configs/shot_classes.yaml`. ShuttleSet's "unknown" type, used for 1,239 serves among other strokes, is left out of shot-type breakdowns. Serves are identified by `ball_round` 1 whatever their label.

## Approaches considered
- **A. A script-generated findings page (chosen).** One script reads the labels, computes each answer, saves the charts as PNGs and writes the numbers between `<!-- results:start/end -->` markers, as the other results pages do. The written conclusions sit outside the markers and are written after reading the numbers.
  - **Why:** recruiters read it on GitHub in minutes, the numbers regenerate exactly, and the calculations are tested.
- **B. An interactive explorer** (pick a player, see their charts). Rejected for now: it shows tooling more than judgement, and it belongs in the Phase 5 app.
- **C. A Jupyter notebook.** Common in portfolios, but outputs go stale against the code, diffs are hard to review, and the calculations can't be tested the way the rest of the repo is. The script's page renders on GitHub just as well.

## Design
- **Tables:** a function builds one row per stroke with:
  - match, set, rally and stroke number;
  - hitter name, opponent name and event;
  - merged shot type, and whether it was a backhand;
  - landing and both player positions in court metres;
  - whether it is the rally's last stroke.

  A second function builds one row per rally with:
  - the server and the rally winner;
  - the score before the rally;
  - the length in strokes;
  - the ending type (winner / out / net / short of net / other / unknown) and the player whose shot ended it.
- **Uncertainty:** a single helper resamples whole matches with replacement (2,000 draws, fixed seed) and returns the 95% percentile interval of any statistic computed from the resampled rows. Question 6 resamples within each player's own matches.
- **Court maps:** landings are drawn as a 2-D density over the receiving half. Shots from the far side are rotated 180°, so every map is from the hitter's point of view. Court lines come from `court.py`'s dimensions.
- **Charts:** one PNG per question in `docs/results/shuttleset_analysis/`, with one colour per category kept the same across charts, labelled axes, and intervals shown as error bars.
- **Code:** `src/badminton_analyzer/analytics/` holds the table builders, the resampling helper and one function per question returning a DataFrame. A separate module draws the charts. `scripts/shuttleset_analysis.py` writes the page and charts.
- **README:** a short "What the labels show" section with the two or three most interesting findings and a link to the page.

## Left to the builder
- Exact chart styling and layout; bin sizes for the length buckets and the density maps.
- How "other" endings (misjudged landings, faults: 55 rallies) are grouped.
- The wording of the conclusions. They must match the numbers and their intervals: a difference whose interval spans zero is reported as "no clear difference".
