# Player Position Results

<!-- results:start -->
Both players' positions at the labelled hits in the held-out test matches' rally clips. Errors are distances on the court between the found and the labelled position.

4,808 of the 4,956 labelled hits are compared, from 475 of the 485 rallies. Left out: 147 have no labelled position; 1 has both players labelled on the same side of the net.

| Player | Labelled positions | Found | Median error | 90% are within | Within 1 m, when found | Found and within 1 m |
| --- | --- | --- | --- | --- | --- | --- |
| near player | 4,808 | 100.0% | 0.49 m | 0.91 m | 92.8% | 92.8% |
| far player | 4,808 | 99.1% | 0.84 m | 1.37 m | 67.9% | 67.3% |

Typical offset away from the camera (positive: found further from it than the label):

| Player | Median offset |
| --- | --- |
| near player | +0.13 m |
| far player | +0.75 m |

### Per match

| Match | Near player found | Near median error | Far player found | Far median error |
| --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 99.9% | 0.49 m | 99.1% | 1.01 m |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 100.0% | 0.47 m | 99.6% | 0.75 m |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 100.0% | 0.46 m | 98.6% | 0.79 m |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 100.0% | 0.60 m | 100.0% | 0.97 m |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 100.0% | 0.45 m | 99.6% | 0.66 m |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 99.8% | 0.55 m | 97.5% | 0.90 m |

### By place on the court

Metres from the player's own back line, by the label (the net is at 6.7 m):

| Metres | Near player found | Near offset | Far player found | Far offset |
| --- | --- | --- | --- | --- |
| under 1 | 100.0% | +0.75 m | 96.4% | +0.51 m |
| 1-2 | 100.0% | +0.63 m | 99.1% | +0.72 m |
| 2-3 | 100.0% | +0.39 m | 99.4% | +0.59 m |
| 3-4 | 100.0% | +0.07 m | 100.0% | +0.85 m |
| 4-5 | 100.0% | -0.18 m | 99.3% | +0.87 m |
| 5 or more | 99.6% | -0.31 m | 96.9% | +0.84 m |

### Movement between hits

Straight-line movement from one labelled hit to the next, added up where the player was found at both:

| Player | Pairs of hits | Labelled | Found | Found against labelled |
| --- | --- | --- | --- | --- |
| near player | 4,330 | 6,613 m | 5,152 m | -22.1% |
| far player | 4,279 | 6,303 m | 6,192 m | -1.8% |

_0 clips failed; pose model yolov8m-pose.pt at 1280 px, run 2026-12-25 at commit `518b286`._
<!-- results:end -->

## Notes

- **What is measured.** The pipeline's own player detection (YOLOv8-pose, then the most confident person on each half of the court), run on the video frame of every usable labelled hit and compared with ShuttleSet's hand-labelled positions of both players. Nothing was fitted to these matches, but frames from two of them were among the first where a larger frame size was tried (next note).
- **Frame size matters.** An earlier version shrank each frame to the detector's default 640 pixels wide and found the far player at only 83.4% of these hits, and at 53.5% in the 2019 Denmark Open match. The pipeline now uses the clips' full 1280 pixels. The problem showed up while preparing the demo: in one NYCU test rally (`match3`, `1_06_06`) the far player was in plain view but found in only 43% of frames, against 100% now. Larger sizes were first tried on frames from the three demo rallies and two of these six matches (the 2019 Denmark Open and Korea Open ones). The size was then chosen on 41 rallies of the validation matches, where the far player was found at 99.5% of hits against 92.4%. The shot model still works on the players found this way: on 251 validation strokes it was right 81.7% of the time, against 82.5% before.
- **What is left out.** Most of the hits left out have no labelled position. They are mostly broadcast close-ups (see [`hits.md`](hits.md)), where the players are hard to find too, so "Found" would probably be lower with them included.
- **The near player is reliable.** They were almost always found, and 92.8% of their labelled positions were found within 1 m.
- **The far player is found almost as often, but placed less exactly.** They were found at 99.1% of hits, and at 97.5% or more in every match. But only 67.3% of their labelled positions were found within 1 m, and the median error is 0.84 m.
- **Far positions sit further back than their labels**, by a typical 0.75 m. Three likely causes, none tested:
  - The label usually marks one foot on the floor, while the pipeline uses the midpoint between the ankles. That was clear in most of the 18 frames checked by eye, so part of the offset is a difference in definition, not an error.
  - The ankles are above the floor.
  - The far half of the court covers few pixels, so a small error in the image is a large one on the court.
- **The near player's small offset hides a pattern.** Its median is +0.13 m, but it runs from -0.31 m close to the net to +0.75 m near the back line. Found positions are squeezed towards the middle of the near half.
- **What this means for distance.** From one hit to the next, the near player's found movement adds up to 22.1% less than the labels say, and the far player's to 1.8% less. That is the only check on distance the labels allow. The report adds up movement over every frame, which they can't check, so it calls its distances estimates. Missed frames lower the distance further, so the report warns when a player was seen in under 90% of frames.
- **Court corners are taken as given.** Labels and found positions use the same corner points from ShuttleSet, so an error in those points doesn't show here. In the app you click the corners yourself: placing both far corners 5 pixels too low or too high (at 1280×720) moves a far player by roughly 0.2 to 0.3 m, and a near player by 0.1 m or less.
- **Not corrected.** The offset could be reduced with a correction fitted on the training matches and applied to the map and distances only. It's left for later, because part of it is the difference in definition above.
- **Rerun:** `positions_run/` holds every compared position. `uv run python scripts/eval_positions.py score` rebuilds the tables above from it.
