# Hit Detection Results

<!-- results:start -->
Every labelled hit in the rally clips of the held-out test matches; a detection counts if it is within ±5 frames of a labelled hit (one-to-one). Hitter side accuracy is over matched pairs whose labelled hitter location is known.

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all rallies | 485 | 2890 | 264 | 2066 | 0.916 | 0.583 | 0.713 | 0.867 (2879) |

### Per match

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 116 | 586 | 76 | 618 | 0.885 | 0.487 | 0.628 | 0.840 (580) |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 74 | 439 | 27 | 379 | 0.942 | 0.537 | 0.684 | 0.756 (439) |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 75 | 587 | 38 | 273 | 0.939 | 0.683 | 0.791 | 0.875 (586) |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 68 | 266 | 43 | 311 | 0.861 | 0.461 | 0.600 | 0.914 (266) |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 78 | 665 | 43 | 263 | 0.939 | 0.717 | 0.813 | 0.936 (661) |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 74 | 347 | 37 | 222 | 0.904 | 0.610 | 0.728 | 0.873 (347) |

### Where these scores came from

- tracker tracknet (weights sha256 fe5de428), pose yolov8m-pose.pt, run 2026-12-23 at commit e452c76; scored 2026-12-24
<!-- results:end -->

## Notes

- **What is measured.** Hit detection is the Phase 2 rule (a sharp turn in the tracked shuttle path next
  to a player), run unchanged on ShuttleSet's test rallies: 4,956 labelled hits in 485 rally clips.
  Nothing was tuned on these matches.
- **Few false hits, many missed ones.** When it reports a hit there almost always was one (precision
  0.92), but it finds 58% of them. Detected hits sit a median of 2 frames before the labelled frame;
  87% are within ±2 frames.
- **Where the misses are** (recall by labelled hit):
  - near-side hitter 0.70, far-side hitter 0.49: far from the camera the shuttle is small and its turn
    spans few pixels;
  - serves 0.40 and the last hit of a rally 0.43, against 0.62 for the hits in between: at the start the
    shuttle is often not yet tracked, and at the end the rally is over before a turn shows;
  - hits whose position ShuttleSet left blank 0.10 (147 hits): mostly broadcast close-ups, where the
    shuttle is out of view.
- **Hitter side.** Of the matched hits, 87% are given to the player on the right side of the net.
- **Effect on shot labels.** The shot models were scored on labelled hits (`shots.md`). In the full
  pipeline a shot only gets a label if its hit is found, and 13% of found hits are given to
  the wrong player, whose crop the video model then classifies.
- **Duplicate labels.** 34 labelled hits share their frame with another hit of the same rally in
  ShuttleSet; only one of each pair can be matched, so they count as misses (recall would be 0.587
  without them).
- **Per-rally data.** `hits_run/` holds every rally's labelled and detected hit frames (`hits_eval.csv`)
  and the run's settings; `uv run python scripts/eval_hits.py score --input docs/results/hits_run/hits_eval.csv`
  recomputes this page.
