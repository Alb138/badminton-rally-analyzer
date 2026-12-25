# Phase 5: Publish the App, Implementation Plan

**Goal:** Put the app online with ready-made examples, publish the weights, and add a write-up and a demo GIF.

**Architecture:** The package's app takes its analyze function, limits and examples as arguments. `space/app.py` supplies the hosted versions. `scripts/publish.py` assembles and uploads.

**Tech Stack:** Gradio 6, Hugging Face Spaces (ZeroGPU), `huggingface_hub`, PyTorch 2.11.

**Spec:** docs/specs/2026-12-25-phase5-publish-design.md

## Global Constraints

- Uploads: at most 600 frames and 1080p.
- Python 3.12, `torch==2.11.0`, Gradio 6 on the Space.
- No script or test reads the Hugging Face token. The account name is never written in a script.
- Nothing is uploaded without the user's approval.
- No AI credit in commits, the Space or the model card.

## Review Focus

1. A visitor whose GPU time has run out: a clear message, and the examples still work.
2. A clip that is too long, too large, or not a readable video: refused with the reason, before any GPU time.
3. A portrait phone video, or a clip whose frame count the container doesn't state: no crash, and the limit still holds.
4. Two visitors at once: neither sees the other's result or corners.
5. A visitor who opens an example and then uploads a clip: old results don't pass for the new clip's.

### Task 1: Split the pipeline into a GPU part and a CPU part

**Files:** `src/badminton_analyzer/pipeline.py`, `tests/test_pipeline.py`

**Produces:** `analyze_rally(video_path, calibration, tracker, pose, shot_classifier, cfg) -> tuple[DataFrame, DataFrame]` (frames, shots); `write_outputs(video_path, frames, shots, out_dir, cfg) -> PipelineOutputs`; `run_pipeline` unchanged for callers.

- [ ] Test: `analyze_rally` writes no files, and `write_outputs` on its result gives the same tables and stats as `run_pipeline`.
- [ ] Implement, run `tests/test_pipeline.py`, commit.

### Task 2: Limits, examples and an injectable analyze step

**Files:** `src/badminton_analyzer/app.py`, `tests/test_app.py`

**Produces:** `Limits(max_frames, max_height)`; `check_clip(video_path, limits) -> str | None` (the problem in plain words); `Example(title, video, report, stats)`; `load_examples(folder) -> list[Example]`; `clear_old(folder, max_age_s)`; `build_app(config_path, analyze_rally=..., limits=None, examples=(), note="")`.

- [ ] Tests: a clip over the frame limit is refused before the models are asked for; frames are counted by reading when the container doesn't state them; an unreadable file gives a message; `gr.Error` passes through; the page opens on the first example; choosing another swaps all three outputs; a new upload clears the old results; `clear_old` removes only old folders.
- [ ] Implement, run `tests/test_app.py`, commit.

### Task 3: The examples and the GIF

**Files:** `scripts/make_examples.py`, `configs/examples.yaml`, two files in `configs/calibrations/`, `docs/demo.gif`

- [ ] Calibrate matches 2 and 3 and check the court lines by eye on a frame.
- [ ] `make_examples.py` runs the pipeline on the three clips into `outputs/space/examples/` (not in git) and cuts the GIF from the first. Look at all three results.

### Task 4: The Space and the publishing script

**Files:** `space/app.py`, `space/README.md`, `space/packages.txt`, `docs/model_card.md`, `scripts/publish.py`, `tests/test_publish.py`

**Produces:** `publish.py assemble --user NAME --out DIR`, `publish.py weights --user NAME`, `publish.py space --user NAME`.

- [ ] Tests: the assembled folder has the app, package, configs, examples and requirements; `torch` is pinned and `yt-dlp` left out; no weights, data or account names from this machine are included.
- [ ] Run the assembled folder locally and look at the page.

### Task 5: Write-up and README

**Files:** `docs/writeup.md`, `README.md`

- [ ] Write both, and check every number against its page.

### Task 6: Review and publish

- [ ] Full suite, linter, whole-branch review by a fresh reviewer, fixes.
- [ ] Ask the user, then upload the weights. Ask the user, then create the Space.
- [ ] Verify as the spec says, on the live page and from a fresh clone. Ask before merging.
