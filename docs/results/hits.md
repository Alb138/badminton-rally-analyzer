# Hit Detection Results

<!-- results:start -->
Every labelled hit in the rally clips of the held-out test matches; a detection counts if it is within ±5 frames of a labelled hit (one-to-one). Hitter side accuracy is over matched pairs whose labelled hitter location is known.

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all rallies | 485 | 4823 | 123 | 133 | 0.975 | 0.973 | 0.974 | 0.996 (4748) |

### Per match

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 116 | 1137 | 49 | 67 | 0.959 | 0.944 | 0.951 | 0.995 (1093) |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 74 | 798 | 20 | 20 | 0.976 | 0.976 | 0.976 | 1.000 (794) |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 75 | 846 | 8 | 14 | 0.991 | 0.984 | 0.987 | 0.998 (845) |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 68 | 563 | 12 | 14 | 0.979 | 0.976 | 0.977 | 1.000 (546) |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 78 | 912 | 11 | 16 | 0.988 | 0.983 | 0.985 | 1.000 (907) |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 74 | 567 | 23 | 2 | 0.961 | 0.996 | 0.978 | 0.984 (563) |

### Where these scores came from

- tracker tracknet (weights sha256 fe5de428), pose /tmp/yolov8m-pose.pt at 1280 px, run 2026-12-28 at commit dfe493a; hits found from its saved tables with the trained model at commit 09731ce; scored 2026-12-29
<!-- results:end -->

## Notes

- **What is measured.** Every labelled hit in ShuttleSet's test rallies: 4,956 hits in 485 rally clips. For
  each frame, a small trained model (about 140,000 numbers, 0.6 MB) says how likely it is that the near or
  the far player is hitting. It sees the tracked shuttle's speed and direction and its place relative to both
  players' boxes and arms, two seconds either way. It never sees the picture itself.
- **Three versions, same test rallies, same tracking:**

  | Version | Precision | Recall | F1 | Smashes found (of 562) | Hitter side |
  | --- | --- | --- | --- | --- | --- |
  | Rule: sharp turns | 0.915 | 0.597 | 0.722 | 26% | 0.912 |
  | Rule: turns and jumps in speed, tuned | 0.891 | 0.854 | 0.872 | 86% | 0.919 |
  | **Trained model** | **0.975** | **0.973** | **0.974** | **99%** | **0.996** |

  The first rule missed smashes because a falling shuttle hit further down hardly turns; it just gets much
  faster. That was noticed on the example rallies and then counted on these test matches.
- **Training.** 22,699 labelled hits in 2,345 rallies from 28 training matches, two of the 30 being left out because
  their video doesn't line up with the labels. `scripts/train_hits.py` trains it in about two minutes; details in
  `hits_run/hit_model_training.json`. What it sees and its two settings (how sure to be, and the smallest gap
  between hits) were chosen on the six validation matches, where F1 is 0.979.
- **Is that too good to be true?** ShuttleSet's clips are cut a set time before the first and after the last
  labelled hit, so a model could learn to read those two hits off the clip's edges. Early trial versions did:
  their F1 fell by about 2 points when validation clips were cut at random moments between hits. This one is
  trained on randomly cut clips, and scores higher on cut clips (0.993) than on whole ones, since the first
  hit is the hardest. In an earlier trial, moving the labels by random amounts brought F1 down to the level of guessing.
- **Where the misses are** (share of labelled hits found): near-side hitter 0.99, far-side hitter 0.98; first
  hit of a rally 0.90, last 0.98, the ones in between 0.99; serve 0.96 and every other shot type 0.98 or more; hits
  whose position ShuttleSet left blank 0.63 (147 hits, mostly broadcast close-ups).
- **False hits.** 123, of which 56 come after the rally's last labelled hit.
- **Timing.** Detected hits sit a median of 0 frames from the labelled frame; 93% are within ±2 frames.
- **Other footage.** All of these are professional singles from broadcast cameras, labelled the same way. The three
  example rallies come from another dataset without hit labels. Checked by eye, one mistake stands out: in the third
  rally, a swing that misses counts as the last shot. Dropping hits after which the shuttle flies on as before would
  fix it, but on the validation matches that loses at least 20 real hits for every false one, so it was left out.
- **One hit per swing.** The third example rally's serve used to be reported twice. Two hits in a row by one player
  within half a second now count as one. That was checked on the validation matches (5 fewer false hits, no real
  hit lost) after the test matches had been scored; scored again, they have 2 fewer false hits and the same F1.
- **Finding the far player more often helped too** (measured with the first rule)**.** The player detector used to shrink each frame to
  640 pixels wide; now it uses 1280. On the same rallies, both times on Kaggle with the same shuttle tracker and hit rule, that
  took recall from 0.583 to 0.597 and hitter side accuracy from 0.867 to 0.912, with precision unchanged at
  0.92. Far-side hits given to the near player fell from 330 to 197.
- **Another computer gives slightly different hits** (measured with the first rule)**.** These scores are from Kaggle. A partial run on a laptop,
  with a different GPU and library versions, covered 110 of the same rallies: 93% of the detected hits agreed
  within 5 frames, and recall on those rallies was 0.494 against Kaggle's 0.486. So a difference of about a
  point between two computers means little.
- **Effect on shot labels.** The shot models were scored on labelled hits (`shots.md`). In the full
  pipeline a shot only gets a label if its hit is found, and one hit in 250 is given to the wrong player,
  whose crop the video model then classifies.
- **Duplicate labels.** 34 labelled hits share their frame with another hit of the same rally in
  ShuttleSet; only one of each pair can be matched, so they count as misses (recall would be 0.984
  without them).
- **Per-rally data.** `hits_run/` holds every rally's labelled and detected hit frames (`hits_eval.csv`)
  and the run's settings; `uv run python scripts/eval_hits.py score --input docs/results/hits_run/hits_eval.csv`
  recomputes this page.
