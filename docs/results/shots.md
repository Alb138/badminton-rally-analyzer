# Shot Recognition Results

<!-- results:start -->
Test split: 4452 strokes from 6 held-out match(es). Macro-F1 weighs all 8 shot types equally.

| Model | Test macro-F1 | Test accuracy | Val macro-F1 (best epoch) | Best epoch | Epochs run |
| --- | --- | --- | --- | --- | --- |
| pose | 0.630 | 0.633 | 0.633 | 37 | 60 |
| video | 0.731 | 0.775 | 0.743 | 11 | 12 |
| majority class (net) | 0.062 | 0.332 | – | – | – |

The majority line always predicts the test set's most common shot type, a ceiling for any constant guess.

### Per-class F1 (test)

| Shot type | Test strokes | pose | video |
| --- | --- | --- | --- |
| serve | 335 | 0.979 | 0.997 |
| net | 1478 | 0.694 | 0.890 |
| smash | 536 | 0.731 | 0.820 |
| lob | 597 | 0.568 | 0.700 |
| clear | 324 | 0.554 | 0.736 |
| drive | 265 | 0.477 | 0.542 |
| drop | 402 | 0.587 | 0.683 |
| push_rush | 515 | 0.447 | 0.482 |

### Confusion matrix: pose (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 333 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| net | 8 | 902 | 2 | 222 | 8 | 122 | 12 | 202 |
| smash | 1 | 5 | 375 | 1 | 65 | 17 | 58 | 14 |
| lob | 1 | 63 | 2 | 384 | 1 | 25 | 1 | 120 |
| clear | 1 | 5 | 48 | 2 | 191 | 15 | 57 | 5 |
| drive | 0 | 41 | 10 | 9 | 8 | 150 | 15 | 32 |
| drop | 1 | 12 | 46 | 3 | 90 | 17 | 228 | 5 |
| push_rush | 0 | 94 | 6 | 134 | 3 | 18 | 3 | 257 |

### Confusion matrix: video (rows true, columns predicted)

| true \ predicted | serve | net | smash | lob | clear | drive | drop | push_rush |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve | 335 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| net | 0 | 1366 | 3 | 40 | 1 | 32 | 10 | 26 |
| smash | 0 | 4 | 449 | 0 | 21 | 8 | 51 | 3 |
| lob | 1 | 50 | 0 | 464 | 0 | 7 | 1 | 74 |
| clear | 0 | 6 | 37 | 1 | 244 | 5 | 28 | 3 |
| drive | 0 | 67 | 15 | 10 | 11 | 126 | 11 | 25 |
| drop | 0 | 18 | 49 | 2 | 62 | 10 | 261 | 0 |
| push_rush | 1 | 79 | 6 | 212 | 0 | 12 | 0 | 205 |

### Where these scores came from

- pose: trained at commit 25e44b8, 60 epochs; best.pt sha256 fe6ef53c; scored 2026-12-24
- video: trained at commit 25e44b8, 12 epochs; best.pt sha256 9c54ddc2; scored 2026-12-24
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
  uses the video model because its validation score is higher (0.743 against 0.633); the test matches were
  scored once, after training.
- **Speed** (`scripts/time_shot_classifiers.py`, RTX 3050 laptop GPU, on the pipeline's own hits): the
  pose model takes 3-6 ms per hit, since the keypoints are already in the frames table. The video model
  takes 190-370 ms per hit on a 13-17 s rally: about 40-50 ms is the model, the rest is reading the clip
  a second time to crop the hitter (1.3-2 s per rally).
- **Pose vs video.** The pose model sees only the hitter's 17 keypoints over 32 frames; it separates
  serves and smashes but mixes shots whose body movement is alike. The video model (R(2+1)D-18, Kinetics
  pre-trained, 16 crops of the hitter) also sees the racket and shuttle and wins on every shot type.
  The pose model overfits: its validation score stops improving after about 35 of 60 epochs.
- **Hardest shot types.** Push/rush is most often taken for a lob (212 of 515), and drive for a net shot:
  both pairs are played from similar positions, and the label depends on where the shuttle goes.
