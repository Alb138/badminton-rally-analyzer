# Hit Detection Results

<!-- results:start -->
Every labelled hit in the rally clips of the held-out test matches; a detection counts if it is within ±5 frames of a labelled hit (one-to-one). Hitter side accuracy is over matched pairs whose labelled hitter location is known.

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all rallies | 485 | 4233 | 516 | 723 | 0.891 | 0.854 | 0.872 | 0.919 (4215) |

### Per match

| Rallies | n | TP | FP | FN | Precision | Recall | F1 | Hitter side accuracy (pairs) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Anders_Antonsen_Sameer_Verma_TOYOTA_THAILAND_OPEN_2021_QuarterFinals | 116 | 961 | 167 | 243 | 0.852 | 0.798 | 0.824 | 0.902 (951) |
| CHEN_Long_CHOU_Tien_Chen_Denmark_Open_2019_QuarterFinal | 74 | 730 | 72 | 88 | 0.910 | 0.892 | 0.901 | 0.922 (730) |
| CHEN_Long_CHOU_Tien_Chen_World_Tour_Finals_Group_Stage | 75 | 757 | 69 | 103 | 0.916 | 0.880 | 0.898 | 0.906 (756) |
| Carolina_Marin_Pornpawee_Chochuwong_HSBC_BWF_WORLD_TOUR_FINALS_2020_SemiFinals | 68 | 457 | 83 | 120 | 0.846 | 0.792 | 0.818 | 0.945 (455) |
| Kento_MOMOTA_CHOU_Tien_Chen_KOREA_OPEN_2019_Final | 78 | 839 | 71 | 89 | 0.922 | 0.904 | 0.913 | 0.954 (834) |
| Viktor_AXELSEN_NG_Ka_Long_Angus_Malaysia_Masters_2020_SemiFinals | 74 | 489 | 54 | 80 | 0.901 | 0.859 | 0.879 | 0.881 (489) |

### Where these scores came from

- tracker tracknet (weights sha256 fe5de428), pose /tmp/yolov8m-pose.pt at 1280 px, run 2026-12-28 at commit dfe493a; hits found from its saved tables with the rule at commit 2e201a6; scored 2026-12-29
<!-- results:end -->

## Notes

- **What is measured.** Every labelled hit in ShuttleSet's test rallies: 4,956 hits in 485 rally clips. The
  rule finds a hit where the tracked shuttle turns sharply, or suddenly speeds up, next to a player.
- **What changed on 2026-12-29.** The first rule only looked for sharp turns. It found 60% of all hits but
  only 26% of smashes (9% of the far player's): on a smash a falling shuttle keeps going down, just much
  faster, so there is hardly a turn. The rule now also counts a sudden jump in speed, follows the path
  across moments of up to 0.4 s without the shuttle, and no longer smooths the path first.

  | Same test rallies, same tracking | Precision | Recall | F1 | Smashes found (of 562) |
  | --- | --- | --- | --- | --- |
  | Sharp turns only | 0.915 | 0.597 | 0.722 | 26% |
  | Turns and jumps in speed, tuned | 0.891 | 0.854 | 0.872 | 86% |

- **How it was tuned.** That smashes were being missed was seen on the example rallies and then counted on
  these test matches. The fix was chosen on the six validation matches only (529 rallies): several hundred
  settings, taking F1 from 0.643 to 0.843. Picking the settings on five of those matches and scoring the
  sixth gives 0.837, so little of the gain is luck. The new rule was then scored once on the test matches,
  and it is better on all six.
- **Where the misses are now** (share of labelled hits found, before in brackets):
  - near-side hitter 0.92 (0.71), far-side hitter 0.83 (0.52);
  - first hit of a rally 0.59 (0.40), last 0.83 (0.44), the ones in between 0.89 (0.64). At the start the
    shuttle is often not tracked yet;
  - by shot: clear 0.95, lob 0.95, push/rush 0.90, net shot 0.89, drive 0.88, smash 0.86, drop 0.79, serve 0.73;
  - hits whose position ShuttleSet left blank 0.18 (0.09), 147 hits: mostly broadcast close-ups, where the
    shuttle is out of view.
- **False hits.** 516, up from 273. 161 of them come after the rally's last labelled hit, when the shuttle
  lands or is picked up: the third example rally ends with one. Ignoring a shuttle that stays put afterwards
  hardly helped on the validation matches (F1 0.846 against 0.843), so it was left out.
- **Timing.** Detected hits sit a median of 1 frame before the labelled frame; 89% are within ±2 frames.
- **Hitter side.** Of the matched hits, 92% are given to the player on the right side of the net. Most of
  the mistakes (253 of 344) are far-side hits given to the near player.
- **Finding the far player more often helped too** (measured with the first rule)**.** The player detector used to shrink each frame to
  640 pixels wide; now it uses 1280. On the same rallies, both times on Kaggle with the same shuttle tracker and hit rule, that
  took recall from 0.583 to 0.597 and hitter side accuracy from 0.867 to 0.912, with precision unchanged at
  0.92. Far-side hits given to the near player fell from 330 to 197.
- **Another computer gives slightly different hits** (measured with the first rule)**.** These scores are from Kaggle. A partial run on a laptop,
  with a different GPU and library versions, covered 110 of the same rallies: 93% of the detected hits agreed
  within 5 frames, and recall on those rallies was 0.494 against Kaggle's 0.486. So a difference of about a
  point between two computers means little.
- **Effect on shot labels.** The shot models were scored on labelled hits (`shots.md`). In the full
  pipeline a shot only gets a label if its hit is found, and 8% of found hits are given to
  the wrong player, whose crop the video model then classifies.
- **Duplicate labels.** 34 labelled hits share their frame with another hit of the same rally in
  ShuttleSet; only one of each pair can be matched, so they count as misses (recall would be 0.862
  without them).
- **Per-rally data.** `hits_run/` holds every rally's labelled and detected hit frames (`hits_eval.csv`)
  and the run's settings; `uv run python scripts/eval_hits.py score --input docs/results/hits_run/hits_eval.csv`
  recomputes this page.
