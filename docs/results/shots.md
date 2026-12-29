# Shot Recognition Results

<!-- results:start -->
Test split: 4448 strokes from 6 held-out match(es). Macro-F1 weighs all 8 shot types equally.

All models are scored on the same strokes; 4 more that not every model could be scored on are left out.

| Model | Test macro-F1 | Test accuracy | Val macro-F1 (best epoch) | Best epoch | Epochs run |
| --- | --- | --- | --- | --- | --- |
| paths | 0.850 | 0.872 | 0.862 | 16 | 16 |
| video | 0.746 | 0.788 | 0.762 | 10 | 12 |
| pose | 0.669 | 0.685 | 0.674 | 49 | 60 |
| majority class (net) | 0.062 | 0.332 | – | – | – |

The majority line always predicts the test set's most common shot type, a ceiling for any constant guess.

### Per-class F1 (test)

| Shot type | Test strokes | paths | video | pose |
| --- | --- | --- | --- | --- |
| serve | 333 | 0.994 | 0.997 | 0.988 |
| net | 1477 | 0.955 | 0.896 | 0.773 |
| smash | 536 | 0.908 | 0.831 | 0.748 |
| lob | 597 | 0.782 | 0.709 | 0.630 |
| clear | 324 | 0.980 | 0.783 | 0.628 |
| drive | 264 | 0.662 | 0.568 | 0.511 |
| drop | 402 | 0.854 | 0.726 | 0.609 |
| push_rush | 515 | 0.667 | 0.460 | 0.470 |

### Confusion matrix: paths (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 331 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| net | 2 | 1396 | 1 | 4 | 0 | 50 | 17 | 7 |
| smash | 0 | 0 | 493 | 0 | 0 | 9 | 33 | 1 |
| lob | 0 | 7 | 0 | 516 | 1 | 9 | 1 | 63 |
| clear | 0 | 0 | 1 | 1 | 316 | 3 | 1 | 2 |
| drive | 0 | 25 | 20 | 10 | 3 | 178 | 10 | 18 |
| drop | 0 | 11 | 32 | 0 | 0 | 13 | 346 | 0 |
| push_rush | 0 | 6 | 3 | 190 | 1 | 12 | 0 | 303 |

### Confusion matrix: video (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 333 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| net | 1 | 1358 | 2 | 51 | 2 | 36 | 12 | 15 |
| smash | 0 | 1 | 480 | 1 | 14 | 4 | 34 | 2 |
| lob | 0 | 34 | 0 | 498 | 1 | 9 | 1 | 54 |
| clear | 0 | 5 | 44 | 4 | 247 | 3 | 21 | 0 |
| drive | 0 | 62 | 19 | 18 | 6 | 134 | 9 | 16 |
| drop | 0 | 17 | 65 | 2 | 37 | 8 | 273 | 0 |
| push_rush | 1 | 77 | 9 | 234 | 0 | 14 | 0 | 180 |

### Confusion matrix: pose (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 330 | 2 | 0 | 0 | 0 | 1 | 0 | 0 |
| net | 3 | 1052 | 1 | 152 | 13 | 124 | 16 | 116 |
| smash | 0 | 2 | 375 | 0 | 61 | 17 | 72 | 9 |
| lob | 0 | 64 | 0 | 418 | 2 | 25 | 1 | 87 |
| clear | 0 | 3 | 36 | 0 | 228 | 12 | 41 | 4 |
| drive | 0 | 39 | 4 | 3 | 8 | 171 | 18 | 21 |
| drop | 1 | 6 | 45 | 0 | 87 | 18 | 241 | 4 |
| push_rush | 1 | 78 | 6 | 157 | 3 | 37 | 1 | 232 |

### Where these scores came from

- paths: trained at commit 7e69f31, 16 epochs; best.pt sha256 44e7323d; scored 2026-12-29
- video: trained at commit ad2082b, 12 epochs; best.pt sha256 e4bce823; scored 2026-12-29
- pose: trained at commit ad2082b, 60 epochs; best.pt sha256 cd2c3db5; scored 2026-12-29
<!-- results:end -->

## Notes

- **The paths model** (240,000 numbers, 1 MB) sees what the hit model sees: the tracked shuttle's speed and
  direction, and where it is relative to both players' boxes and arms, plus both players' places on the court,
  from 0.8 s before the hit to 1.6 s after. It never sees the picture. It was trained on 21,754 strokes in 2,345
  rallies from 28 matches (`scripts/train_shot_paths.py`, two and a half minutes on a laptop).
- **It wins on all 6 test matches**, by 8.5 points of accuracy over the video model (95% interval 6.1 to 10.9,
  resampling whole matches). Mixing in the video model's answers lowered the validation score at every share
  tried, so it is used alone.
- **This isn't "paths beat video" in general.** The video model's crops follow the hitter for 0.64 s either side of
  the hit, so the shuttle soon leaves them. The paths model sees the shuttle's flight, the opponent, and a longer
  time after the hit.
- **Checks for a shortcut**, in trials on the validation matches: trained on shuffled labels it only ever guesses the
  most common shot (0.317 right); last shots of a rally, where the clip's end could give something away, score
  no better than the others (0.89 against 0.90); and seeing only half a second either side of the hit it still gets
  0.88 right, against 0.90 with everything.
- **In the full pipeline** (`shots_run/whole_chain_test.json`): of 4,796 labelled strokes with a known type, 4,728 are found by
  the hit model and 4,125 of those are named right (87.2%). So 86.0% of all shots are both found and named right.
- **Data for the video and pose models.** ShuttleSet strokes from 42 matches, cut from the YouTube broadcasts around each labelled
  hit (±0.64 s). 30,120 of 33,381 labelled strokes were kept (`strokes_extract_report.csv`); the rest
  had no detected player at the labelled spot. Strokes ShuttleSet marks as unknown type are left out.
  The scores cover kept strokes only, and the share dropped differs by shot type (under 1% of serves,
  about 15% of drops and drives), so the hardest strokes to see are under-represented.
- **Two training matches left out.** In the Sudirman Cup 2019 matches listed in
  `configs/shuttleset_excluded.yaml`, the labelled hit times land on close-ups and between-rally shots, so
  the YouTube video is not the one that was labelled. Validation and test matches are unaffected.
- **Selection.** Each model's checkpoint is the epoch with the best validation macro-F1, and the pipeline
  uses the paths model because its validation score is higher (0.862, against 0.762 and 0.674); each model was
  scored on the test matches once, after training.
- **Player boxes.** Training and these scores use players found on frames shrunk to 640 pixels wide. The pipeline
  now looks for players at 1280 pixels ([`positions.md`](positions.md)). On 251 validation strokes the video model
  was right 81.7% of the time with the new boxes and 82.5% with the old ones, a difference of 2 strokes.
- **Speed** (`scripts/time_shot_classifiers.py`, RTX 3050 laptop GPU, on the pipeline's own hits): the paths
  model takes about 2 ms per hit on the laptop's processor, since everything it reads has already been tracked. The
  pose model takes 3-6 ms per hit, since the keypoints are already in the frames table. The video model
  takes 160-370 ms per hit on a 13-17 s rally: about 40-50 ms is the model, the rest is reading the clip
  a second time to crop the hitter (1.3-2 s per rally).
- **Pose vs video.** The pose model sees only the hitter's 17 keypoints over 32 frames; it separates
  serves and smashes but mixes shots whose body movement is alike. The video model (R(2+1)D-18, Kinetics
  pre-trained, 16 crops of the hitter) also sees the racket and beats it on every shot type but
  push/rush, where the two are level (0.46 and 0.47).
- **Augmentation fix.** The first runs of both models (commit 25e44b8) gave every stroke the same mirror
  flip, and the video model the same crop, in every epoch: the training loader's worker processes kept the
  first epoch's settings. With that fixed (5f9fc3b) and both models retrained, test macro-F1 rose from
  0.630 to 0.669 (pose) and from 0.731 to 0.746 (video), and the pose model overfits less (its final
  training loss is 0.43, not 0.17). The tables above are from the retrained models.
- **Hardest shot types.** Push/rush is still often taken for a lob (190 of 515, down from 234 for the video model):
  both go from the front of the court to the back, and differ mostly in how high the shuttle flies. Drive is mixed up with
  net shots, smashes and push/rush.
