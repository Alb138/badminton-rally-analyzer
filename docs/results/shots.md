# Shot Recognition Results

<!-- results:start -->
Test split: 4452 strokes from 6 held-out match(es). Macro-F1 weighs all 8 shot types equally.

| Model | Test macro-F1 | Test accuracy | Val macro-F1 (best epoch) | Best epoch | Epochs run |
| --- | --- | --- | --- | --- | --- |
| pose | 0.669 | 0.685 | 0.674 | 49 | 60 |
| video | 0.746 | 0.787 | 0.762 | 10 | 12 |
| majority class (net) | 0.062 | 0.332 | – | – | – |

The majority line always predicts the test set's most common shot type, a ceiling for any constant guess.

### Per-class F1 (test)

| Shot type | Test strokes | pose | video |
| --- | --- | --- | --- |
| serve | 335 | 0.988 | 0.997 |
| net | 1478 | 0.773 | 0.896 |
| smash | 536 | 0.748 | 0.831 |
| lob | 597 | 0.630 | 0.708 |
| clear | 324 | 0.628 | 0.783 |
| drive | 265 | 0.510 | 0.567 |
| drop | 402 | 0.609 | 0.725 |
| push_rush | 515 | 0.470 | 0.460 |

### Confusion matrix: pose (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 332 | 2 | 0 | 0 | 0 | 1 | 0 | 0 |
| net | 3 | 1053 | 1 | 152 | 13 | 124 | 16 | 116 |
| smash | 0 | 2 | 375 | 0 | 61 | 17 | 72 | 9 |
| lob | 0 | 64 | 0 | 418 | 2 | 25 | 1 | 87 |
| clear | 0 | 3 | 36 | 0 | 228 | 12 | 41 | 4 |
| drive | 0 | 40 | 4 | 3 | 8 | 171 | 18 | 21 |
| drop | 1 | 6 | 45 | 0 | 87 | 18 | 241 | 4 |
| push_rush | 1 | 78 | 6 | 157 | 3 | 37 | 1 | 232 |

### Confusion matrix: video (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 335 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| net | 1 | 1358 | 2 | 52 | 2 | 36 | 12 | 15 |
| smash | 0 | 1 | 480 | 1 | 14 | 4 | 34 | 2 |
| lob | 0 | 34 | 0 | 498 | 1 | 9 | 1 | 54 |
| clear | 0 | 5 | 44 | 4 | 247 | 3 | 21 | 0 |
| drive | 0 | 62 | 19 | 18 | 6 | 134 | 10 | 16 |
| drop | 0 | 17 | 65 | 2 | 37 | 8 | 273 | 0 |
| push_rush | 1 | 77 | 9 | 234 | 0 | 14 | 0 | 180 |

### Where these scores came from

- pose: trained at commit ad2082b, 60 epochs; best.pt sha256 cd2c3db5; scored 2026-12-24
- video: trained at commit ad2082b, 12 epochs; best.pt sha256 e4bce823; scored 2026-12-24
<!-- results:end -->

## Notes

- **Data.** ShuttleSet strokes from 42 matches, cut from the YouTube broadcasts around each labelled
  hit (±0.64 s). 30,120 of 33,381 labelled strokes were kept (`strokes_extract_report.csv`); the rest
  had no detected player at the labelled spot. Strokes ShuttleSet marks as unknown type are left out.
  The scores cover kept strokes only, and the share dropped differs by shot type (under 1% of serves,
  about 15% of drops and drives), so the hardest strokes to see are under-represented.
- **Two training matches left out.** In the Sudirman Cup 2019 matches listed in
  `configs/shuttleset_excluded.yaml`, the labelled hit times land on close-ups and between-rally shots, so
  the YouTube video is not the one that was labelled. Validation and test matches are unaffected.
- **Selection.** Each model's checkpoint is the epoch with the best validation macro-F1, and the pipeline
  uses the video model because its validation score is higher (0.762 against 0.674); the test matches were
  scored once, after training.
- **Player boxes.** Training and these scores use players found on frames shrunk to 640 pixels wide. The pipeline
  now looks for players at 1280 pixels ([`positions.md`](positions.md)). On 251 validation strokes the video model
  was right 81.7% of the time with the new boxes and 82.5% with the old ones, a difference of 2 strokes.
- **Speed** (`scripts/time_shot_classifiers.py`, RTX 3050 laptop GPU, on the pipeline's own hits): the
  pose model takes 3-6 ms per hit, since the keypoints are already in the frames table. The video model
  takes 160-370 ms per hit on a 13-17 s rally: about 40-50 ms is the model, the rest is reading the clip
  a second time to crop the hitter (1.3-2 s per rally).
- **Pose vs video.** The pose model sees only the hitter's 17 keypoints over 32 frames; it separates
  serves and smashes but mixes shots whose body movement is alike. The video model (R(2+1)D-18, Kinetics
  pre-trained, 16 crops of the hitter) also sees the racket and shuttle and wins on every shot type but
  push/rush, where the two are level (0.46 and 0.47).
- **Augmentation fix.** The first runs of both models (commit 25e44b8) gave every stroke the same mirror
  flip, and the video model the same crop, in every epoch: the training loader's worker processes kept the
  first epoch's settings. With that fixed (5f9fc3b) and both models retrained, test macro-F1 rose from
  0.630 to 0.669 (pose) and from 0.731 to 0.746 (video), and the pose model overfits less (its final
  training loss is 0.43, not 0.17). The tables above are from the retrained models.
- **Hardest shot types.** Push/rush is most often taken for a lob (234 of 515), and drive for a net shot
  (62 of 265):
  both pairs are played from similar positions, and the label depends on where the shuttle goes.
