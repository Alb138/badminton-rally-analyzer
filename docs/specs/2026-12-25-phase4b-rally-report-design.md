# Phase 4b: A Report for Each Uploaded Rally: Design

Parent design: `2026-11-15-badminton-analyzer-design.md` (Phases: 4). This is the second part of Phase 4, after the ShuttleSet analysis (4a).

## Intent
Someone trying the demo, most likely a recruiter, should understand a rally at a glance. Today the app shows the annotated video and a block of raw JSON. This replaces the JSON with a one-page picture: how each player moved, and which shots were found.

The user approved this design in conversation on 2026-12-25 ("Go ahead").

## What the evidence says
- **Positions are the reliable part.** On one ShuttleSet rally, detected positions were a median 0.5 m from the hand labels. That's one rally with a fitted time offset, so it gets measured properly here.
- **Shots are the weak part.** The pipeline finds 58% of hits (near player 70%, far player 49%; `docs/results/hits.md`).

So the report leads with movement, and calls shots "found", never the rally's full count.

## Goals
- **`report.png`** next to the annotated video for every pipeline run, from the command line and the app:
  - a header with the clip's length and the number of shots found;
  - for each player, a map of where they spent their time on their own half, where their found shots were hit from, distance covered, and the share of frames they were seen in;
  - a timeline of the found shots, near and far, with their types;
  - a note on how many shots are usually missed.
- **A measured position error** over the six ShuttleSet test matches, on its own results page, quoted in the README and the report's note.

## Rules
- **Missing data is stated, not filled in.** Below 90% of frames seen, the report says the distance is probably too low. A player never seen gets "not seen", not a distance of 0.
- **Accuracy is scored on the pipeline's own player detection**, not on the poses saved for shot training. Those were chosen for being near the labelled position, which would make the error look smaller than it is.
- **Maps match the video:** the far player's back line is at the top, the near player's at the bottom.

## Non-goals
- Finding more of the missed shots. That needs a learned hit detector, its own project.
- An interactive report, comparisons between rallies, or joining clips into a match.
- Measuring distance covered against ground truth: the labels only give positions at hits.

## Approaches considered
- **A. One image drawn by the pipeline (chosen).** Works in the app, on the command line and in the README, and needs nothing new installed.
- **B. An HTML page with interactive charts.** Nicer to explore, but it can't be shown in the README, and one rally has little to explore.
- **C. Drawing the stats onto the video.** The video already carries the shuttle path, skeletons and court inset; more would crowd it.

## Left to the builder
Layout, colours (each player keeps their colour from the annotated video), cell sizes, and label placement on the timeline.
