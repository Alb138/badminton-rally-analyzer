# Shuttle Tracking Results

Scored with the TrackNetV2/V3 protocol (`src/badminton_analyzer/tracking/evaluate.py`):
tolerance 4 px at 512 px width (10 px at 1280x720); precision = TP/(TP+FP1+FP2), recall = TP/(TP+FN).
`test` is the NYCU dataset's official test set (3 professional matches); `amateur_test` is its 3 amateur matches.
fps is wall-clock frames per second of each tracker's `track()` on this machine, startup included.

<!-- results:start -->
### test

| tracker | precision | recall | F1 | accuracy | TP | FP1 | FP2 | FN | TN | frames | fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracknetv3 | 0.886 | 0.982 | 0.932 | 0.887 | 9815 | 477 | 783 | 176 | 1405 | 12656 | 4.8 |
| yolo | 0.708 | 0.881 | 0.785 | 0.684 | 7290 | 2195 | 816 | 983 | 1372 | 12656 | 34.0 |

### amateur_test

| tracker | precision | recall | F1 | accuracy | TP | FP1 | FP2 | FN | TN | frames | fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracknetv3 | 0.897 | 0.999 | 0.945 | 0.897 | 8481 | 146 | 825 | 8 | 6 | 9466 | 5.9 |
| yolo | 0.069 | 0.300 | 0.113 | 0.073 | 558 | 6776 | 695 | 1301 | 136 | 9466 | 33.1 |

<!-- results:end -->

## Notes
