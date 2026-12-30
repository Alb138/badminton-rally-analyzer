# Full-Match Page: Design

**Goal.** A second page on the dashboard that shows whole professional matches as the video analysis saw them, so a visitor
can explore results without uploading anything. The user asked for the site to be a dashboard only.

**Data.** The 12 validation and test matches (1,014 rallies) whose rallies were already tracked on Kaggle. No model was
trained on them; the six validation matches were used to choose settings. No new GPU runs.

**What comes from where**

| From the hand labels (ShuttleSet) | From the video analysis |
| --- | --- |
| when each rally starts and ends, the score, who won it, the court's corners, which player is on which side | both players' positions, metres covered, the moments of the shots, who hit them, the shot types |

The page says this, and shows for each match how many labelled shots the analysis found and named the same.

**Page, top to bottom**
1. Pick a match.
2. The match as a strip of rallies: one bar each, up or down for who won it, taller for more shots. Click to replay.
3. The replay: YouTube's own player with BWF TV's video of the match, moved to the rally, and beside it both players as dots
   on a drawn court, their shots and metres. No copies of the broadcast, which isn't ours to republish. The court follows the
   video's clock and waits while it loads. If the video can't play, the drawn replay runs by itself, and a link opens the
   rally on YouTube. The shuttle's height can't be known from one camera, so it is drawn straight from hitter to hitter.
4. For the whole match or one game: where each player stood, and which shots they used.
5. Game by game: rallies, shots and metres.

**Sides.** Players change ends after each game and when the leader reaches 11 in the third. Within each such part, the
labelled positions of the hitters decide by majority who is near; a single mislabelled stroke can't flip a rally.

**Limits.** Distances cover rallies only, are estimates, and are too low where a player was out of the picture. The far
player is placed about 0.75 m too far back; as players change ends, both are affected.

**Files.** `src/badminton_analyzer/match_view.py` (data for one match), `scripts/build_dashboard_matches.py`
(writes `dashboard/static/matches/*.json`), `dashboard/matches_page.py`, `dashboard/match_view/` (strip and replay).
