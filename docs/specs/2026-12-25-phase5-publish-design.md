# Phase 5: Publish the App

## Intent

Someone reading the author's CV, most likely a recruiter with two minutes, should be able to see the project work without installing anything, and then read what was learned from it. A second reader, technical, should be able to clone the repo and run it.

## Goals

- A public page that shows finished rallies the moment it opens, and analyzes a visitor's own short clip.
- The trained weights downloadable, so a fresh clone runs with the commands in the README.
- A one-page write-up and a demo GIF.

## Non-goals

- Accounts, saved results, or doubles and full matches.
- The interactive ShuttleSet explorer that the Phase 4a design left for "the Phase 5 app". The analysis page already answers its questions; it can be added later.
- Correcting the far player's position offset, or a learned hit detector.

## Anti-goals

- A page that looks broken when the free GPU time has run out.
- Showing only flattering rallies, or accuracy without its limits.
- Keeping or publishing what visitors upload.

## Approaches

Hugging Face no longer lets free accounts create Gradio Spaces on its standard hardware (checked 2026-12-25).

- **A. A Gradio Space on ZeroGPU, opening on precomputed examples.** Free for accounts older than 30 days. Visitors get a small daily amount of GPU time. **Chosen by the user.**
- **B. A static page with the examples only.** Free and never runs out, but nobody can try their own clip.
- **C. The PRO plan at $9 a month.** The same app, with more GPU time for the owner only.

## Design

**One app, two homes.** The Space runs the same `badminton_analyzer.app` as the local app. `space/app.py` only adds what hosting needs: the GPU decorator, the limits and the examples.

**GPU time.** On one 13.2-second rally (RTX 3050 laptop), tracking, pose and shot recognition took 22.8 s, and drawing the video and report another 7.8 s. So the pipeline splits in two: `analyze_rally` (needs the GPU) and `write_outputs` (doesn't). Only the first runs inside the Space's GPU call, with a time limit that depends on the clip's length.

**Limits on uploads.** At most 600 frames (20 s at 30 frames a second) and 1080p. Checked before any GPU time is used, with a message that says what to do.

**Running out of GPU time** shows Hugging Face's own message, and the examples stay on the page.

**Examples.** The first rally of 10 to 15 seconds from each of the three NYCU test matches: `match1/1_05_03`, `match2/1_03_03`, `match3/1_06_06`. The rule is fixed in advance so they aren't picked for looking good. None of these matches is in any of our models' training data. The amateur clips are left out: their near court corners are out of view, and they show private people. The dataset is credited beside them.

**Uploads** are stored only while needed: files older than an hour are deleted. The page says so.

**Weights** go in a public Hugging Face model repo with a card saying what they were trained on and how they score. Only the two models the pipeline uses are published. The YOLOv8-pose weights keep downloading from Ultralytics.

**Publishing** is done by `scripts/publish.py`, which assembles the Space's folder and uploads it. The account name is a command-line argument, and the login is the user's own `hf auth login`; no script reads the token.

**Write-up** in `docs/writeup.md`: the question, what was built, what worked, what didn't, what's next. Every number comes from a results page.

## Needs the user

- Logging in to Hugging Face, and their account name.
- Approval before each upload: the weights (about 170 MB) and the public Space.

## Verification

- The Space opens on a finished example, switches between examples, and analyzes a short uploaded clip.
- A clip that is too long is refused without using GPU time.
- A fresh clone plus the README steps runs the pipeline on a clip, and gives the same shots as the original checkout.
