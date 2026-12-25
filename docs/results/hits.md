# Hit Detection Results

<!-- results:start -->
Every labelled hit in the rally clips of the held-out test matches; a detection counts if it is within ±5 frames of a labelled hit (one-to-one). Hitter side accuracy is over matched pairs whose labelled hitter location is known.

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all rallies | 485 | 2957 | 273 | 1999 | 0.915 | 0.597 | 0.722 | 0.912 (2946) |

### Per match

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 116 | 598 | 79 | 606 | 0.883 | 0.497 | 0.636 | 0.890 (593) |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 74 | 474 | 33 | 344 | 0.935 | 0.579 | 0.715 | 0.905 (474) |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 75 | 591 | 37 | 269 | 0.941 | 0.687 | 0.794 | 0.888 (590) |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 68 | 275 | 42 | 302 | 0.868 | 0.477 | 0.615 | 0.953 (274) |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 78 | 673 | 47 | 255 | 0.935 | 0.725 | 0.817 | 0.960 (669) |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 74 | 346 | 35 | 223 | 0.908 | 0.608 | 0.728 | 0.879 (346) |

### Where these scores came from

- tracker tracknet (weights sha256 fe5de428), pose yolov8m-pose.pt at 1280 px, run 2026-12-25 at commit 5cdc54f; scored 2026-12-25
<!-- results:end -->

## Notes

- **What is measured.** Hit detection is the Phase 2 rule (a sharp turn in the tracked shuttle path next
  to a player), run unchanged on ShuttleSet's test rallies: 4,956 labelled hits in 485 rally clips.
  The rule was not tuned on these matches. The player detector's frame size was first tried on a few
  frames from two of them, then chosen on validation matches ([`positions.md`](positions.md)).
- **Few false hits, many missed ones.** When it reports a hit there almost always was one (precision
  0.92), but it finds 60% of them. Detected hits sit a median of 2 frames before the labelled frame;
  87% are within ±2 frames.
- **Where the misses are** (recall by labelled hit):
  - near-side hitter 0.71, far-side hitter 0.52: far from the camera the shuttle is small and its turn
    spans few pixels;
  - serves 0.40 and the last hit of a rally 0.44, against 0.64 for the hits in between: at the start the
    shuttle is often not yet tracked, and at the end the rally is over before a turn shows;
  - hits whose position ShuttleSet left blank 0.09 (147 hits): mostly broadcast close-ups, where the
    shuttle is out of view.
- **Hitter side.** Of the matched hits, 91% are given to the player on the right side of the net. Most of
  the mistakes (197 of 258) are far-side hits given to the near player.
- **Finding the far player more often helped here too.** The player detector used to shrink each frame to
  640 pixels wide; now it uses 1280. On the same rallies, both times on Kaggle with the same shuttle tracker and hit rule, that
  took recall from 0.583 to 0.597 and hitter side accuracy from 0.867 to 0.912, with precision unchanged at
  0.92. Far-side hits given to the near player fell from 330 to 197.
- **Another computer gives slightly different hits.** These scores are from Kaggle. A partial run on a laptop,
  with a different GPU and library versions, covered 110 of the same rallies: 93% of the detected hits agreed
  within 5 frames, and recall on those rallies was 0.494 against Kaggle's 0.486. So a difference of about a
  point between two computers means little.
- **Effect on shot labels.** The shot models were scored on labelled hits (`shots.md`). In the full
  pipeline a shot only gets a label if its hit is found, and 9% of found hits are given to
  the wrong player, whose crop the video model then classifies.
- **Duplicate labels.** 34 labelled hits share their frame with another hit of the same rally in
  ShuttleSet; only one of each pair can be matched, so they count as misses (recall would be 0.601
  without them).
- **Per-rally data.** `hits_run/` holds every rally's labelled and detected hit frames (`hits_eval.csv`)
  and the run's settings; `uv run python scripts/eval_hits.py score --input docs/results/hits_run/hits_eval.csv`
  recomputes this page.
