# Player Position Results

<!-- results:start -->
Both players' positions at the labelled hits in the held-out test matches' rally clips. Errors are distances on the court between the found and the labelled position.

4,808 of the 4,956 labelled hits are compared, from 475 of the 485 rallies. Left out: 147 have no labelled position; 1 has both players labelled on the same side of the net.

| Player | Labelled positions | Found | Median error | 90% are within | Within 1 m, when found | Found and within 1 m |
| --- | --- | --- | --- | --- | --- | --- |
| near player | 4,808 | 100.0% | 0.51 m | 0.94 m | 91.8% | 91.8% |
| far player | 4,808 | 83.4% | 0.85 m | 1.41 m | 65.7% | 54.8% |

Typical offset away from the camera (positive: found further from it than the label):

| Player | Median offset |
| --- | --- |
| near player | +0.17 m |
| far player | +0.76 m |

### Per match

| Match | Near player found | Near median error | Far player found | Far median error |
| --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 99.9% | 0.52 m | 81.5% | 1.00 m |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 100.0% | 0.49 m | 53.5% | 0.73 m |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 100.0% | 0.49 m | 96.0% | 0.86 m |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 100.0% | 0.64 m | 81.9% | 0.95 m |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 100.0% | 0.47 m | 93.1% | 0.67 m |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 99.8% | 0.55 m | 96.8% | 0.91 m |

### By place on the court

Metres from the player's own back line, by the label (the net is at 6.7 m):

| Metres | Near player found | Near offset | Far player found | Far offset |
| --- | --- | --- | --- | --- |
| under 1 | 100.0% | +0.78 m | 73.0% | +0.62 m |
| 1-2 | 100.0% | +0.65 m | 86.0% | +0.77 m |
| 2-3 | 100.0% | +0.41 m | 93.1% | +0.64 m |
| 3-4 | 100.0% | +0.11 m | 89.4% | +0.89 m |
| 4-5 | 100.0% | -0.17 m | 66.3% | +0.78 m |
| 5 or more | 99.6% | -0.34 m | 57.0% | +0.76 m |

### Movement between hits

Straight-line movement from one labelled hit to the next, added up where the player was found at both:

| Player | Pairs of hits | Labelled | Found | Found against labelled |
| --- | --- | --- | --- | --- |
| near player | 4,332 | 6,620 m | 5,072 m | -23.4% |
| far player | 3,078 | 4,353 m | 4,487 m | +3.1% |

_0 clips failed; pose model yolov8m-pose.pt, run 2026-12-25 at commit `155a6ec`._
<!-- results:end -->

## Notes

- **What is measured.** The pipeline's own player detection (YOLOv8-pose, then the most confident person on each half of the court), run on the video frame of every usable labelled hit and compared with ShuttleSet's hand-labelled positions of both players. Nothing was tuned on these matches.
- **What is left out.** Most of the hits left out have no labelled position. They are mostly broadcast close-ups (see [`hits.md`](hits.md)), where the players are hard to find too, so "Found" would probably be lower with them included.
- **The near player is reliable.** They were almost always found, and 91.8% of their labelled positions were found within 1 m.
- **The far player is much less so.** They were missed at about one hit in six, and only 54.8% of their labelled positions were found within 1 m. At the 2019 Denmark Open they were found at only 53.5% of hits; in the other five matches, at 81.5% to 96.8%.
- **The misses are not spread evenly.** The far player was found at 93.1% of hits when 2 to 3 m from their back line, but at 57.0% when 5 m or more from it (close to the net) and 73.0% when within 1 m of it. So the report's map shows too little of the far player's time at both ends.
- **Far positions sit further back than their labels**, by a typical 0.76 m. Three likely causes, none tested:
  - The label usually marks one foot on the floor, while the pipeline uses the midpoint between the ankles. That was clear in most of the 18 frames checked by eye, so part of the offset is a difference in definition, not an error.
  - The ankles are above the floor.
  - The far half of the court covers few pixels, so a small error in the image is a large one on the court.
- **The near player's small offset hides a pattern.** It averages +0.17 m, but runs from -0.34 m close to the net to +0.78 m near the back line. Found positions are squeezed towards the middle of the near half.
- **What this means for distance.** From one hit to the next, the near player's found movement adds up to 23.4% less than the labels say, and the far player's to 3.1% more. That is the only check on distance the labels allow. The report adds up movement over every frame, which they can't check, so it calls its distances estimates. Missed frames lower the distance further, so the report warns when a player was seen in under 90% of frames.
- **Court corners are taken as given.** Labels and found positions use the same corner points from ShuttleSet, so an error in those points doesn't show here. In the app you click the corners yourself: placing both far corners 5 pixels too low or too high (at 1280×720) moves a far player by roughly 0.2 to 0.3 m, and a near player by 0.1 m or less.
- **Not corrected.** The offset could be reduced with a correction fitted on the training matches and applied to the map and distances only. It's left for later, because part of it is the difference in definition above.
- **Rerun:** `positions_run/` holds every compared position. `uv run python scripts/eval_positions.py score` rebuilds the tables above from it.
