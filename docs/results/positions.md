# Player Position Results

<!-- results:start -->
Both players' positions at every labelled hit in the held-out test matches' rally clips. Errors are distances on the court, over the positions where the player was found.

| Player | Labelled positions | Player found | Median error | 90% are within | Within 1 m |
| --- | --- | --- | --- | --- | --- |
| both | 9,616 | 91.7% | 0.65 m | 1.22 m | 79.9% |
| near player | 4,808 | 100.0% | 0.51 m | 0.94 m | 91.8% |
| far player | 4,808 | 83.4% | 0.85 m | 1.41 m | 65.7% |

Typical offset away from the camera (positive: placed too far from it):

| Player | Median offset |
| --- | --- |
| near player | +0.17 m |
| far player | +0.76 m |

### Per match

| Match | Labelled positions | Player found | Median error | 90% are within | Within 1 m |
| --- | --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 2,254 | 90.7% | 0.72 m | 1.39 m | 72.3% |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 1,610 | 76.8% | 0.58 m | 1.04 m | 88.8% |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 1,708 | 98.0% | 0.65 m | 1.18 m | 80.9% |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 1,094 | 91.0% | 0.75 m | 1.28 m | 73.0% |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 1,820 | 96.5% | 0.57 m | 1.03 m | 89.0% |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 1,130 | 98.3% | 0.74 m | 1.30 m | 74.4% |

_485 rallies, 0 clips failed; pose model yolov8m-pose.pt, run 2026-12-25 at commit `6bdce35`._
<!-- results:end -->

## Notes

- **What is measured.** The pipeline's own player detection (YOLOv8-pose, then the most confident person on each half of the court), run on the video frame of every labelled hit and compared with ShuttleSet's hand-labelled positions of both players. Nothing was tuned on these matches. Hits with a missing position, or with both players labelled on the same side of the net, are left out.
- **The near player is reliable.** They were always found, and 91.8% of their positions are within 1 m of the label.
- **The far player is less so.** They were missed in about one frame in six, mostly in particular matches: at the 2019 Denmark Open, only 76.8% of both players' positions were found.
- **Far positions sit too far back.** The typical far-player position is 0.76 m further from the camera than its label, and the near player's 0.17 m. Two likely causes, neither tested: the position is taken at the ankles, which are above the floor, and the far half of the court covers few pixels, so a small error in the image is a large one on the court.
- **What this means for the rally report.** A steady offset moves the far player's map back but hardly changes the distance covered, because distance adds up movement between frames. Missed frames do lower the distance, so the report warns when a player was seen in under 90% of frames. Distance itself can't be checked here: the labels only give positions at hits.
- **Not corrected.** The offset could be removed with a correction fitted on the training matches. That would also change which people count as on court, and so the hit results in [`hits.md`](hits.md), so it's left for a later change.
- **Rerun:** `positions_run/` holds every compared position. `uv run python scripts/eval_positions.py score` rebuilds this page from it.
