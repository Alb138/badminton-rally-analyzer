# Match explorer: design

**Why.** The project shows computer vision well, but its match analysis is only a page of fixed charts. An interactive page over the same data shows the analysis side, which is what data analyst internships ask for.

**What.** A Streamlit page over ShuttleSet's hand labels: 44 professional singles matches, 36,483 strokes, 27 players. The video demo keeps running on Hugging Face, because it needs a GPU; the page shows it in a frame when a visitor asks to upload a clip.

## The page

Men's or women's singles and a player are picked at the top (Streamlit hides a side panel on phones). Four tabs:

1. **Player:** where their shots land, which shots they play after the serve, how their rallies end.
2. **Compare two players:** the same three, side by side, each difference with a verdict.
3. **One match:** the score point by point in each set, and each player's winners and errors.
4. **Main findings:** the answers from `docs/results/shuttleset_analysis.md`, with its charts and a link to it.

## Rules

- The number of matches is always shown. 11 of the 27 players have one match.
- A difference is called clear only if its 95% interval excludes zero **and** both players have at least 5 matches. Eight players do, one of them a woman. Below that the page says there are too few matches.
- Intervals resample whole matches, as in the analysis. When the two players have met, they share matches, so all their matches are resampled together.
- The numbers come from the tested functions in `badminton_analyzer.analytics`, so they equal the analysis page's.
- "Error" never means "unforced error": the labels don't separate them. The page says so.
- ShuttleSet is MIT-licensed: the copied tables carry its notice and a credit.

## Approaches

- **Streamlit Community Cloud, in this repo (chosen).** Free, reuses the analysis code. It sleeps after 12 hours without visitors.
- **A separate repo.** Cleaner to look at, but it would copy the analysis code.
- **A second page on Hugging Face.** No separate account, but the user asked for Streamlit, which analyst roles name more often.

## Not included

Video processing on Streamlit's servers, the pipeline's own detections (they miss 40% of hits), accounts, and data entry.

## Parts

- `scripts/build_dashboard_data.py`: writes the tables the page reads, from the raw labels.
- `dashboard/data/`: those tables and the data's licence.
- `dashboard/views.py`: charts and texts from tables, without Streamlit.
- `dashboard/app.py`: the page.
- `dashboard/requirements.txt`: only what the page needs, at the versions in `uv.lock`. Streamlit looks there before the repo's root, so PyTorch is never installed.

## Change after the first look: the video comes first

The user expected to see a video being analyzed first, with its stats beside it, not a page of player statistics. So the site now has two pages:

1. **Rally video** (opens first). One of three finished rallies plays with the shuttle, skeletons and shot names drawn over it. A court beside it shows both players moving, with each player's distance and shots found at their own end. Below, a timeline of the shots, slow motion, and a switch for the drawing. The numbers come from the same tables as the rally report, so the final ones agree with it. A visitor's own clip still goes through the Hugging Face page.
2. **Pro players.** The four tabs above, unchanged.

The view is plain HTML, CSS and JavaScript (`dashboard/rally_view`), fed by `badminton_analyzer.rally_view`. It draws in the browser rather than into the video, so it stays sharp and can be switched off.

Not included: analyzing a whole match. That needs automatic rally cutting and court corners, more shots found, and computing ahead of time.
