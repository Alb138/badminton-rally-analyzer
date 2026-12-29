---
license: agpl-3.0
library_name: pytorch
tags:
  - badminton
  - object-tracking
  - action-recognition
---

# Badminton Rally Analyzer: trained weights

Two PyTorch models from the [Badminton Rally Analyzer](https://github.com/Alb138/badminton-rally-analyzer). Its README shows how to run them.

| File | What it does | Trained on | Score on held-out matches |
| --- | --- | --- | --- |
| `tracknet_best.pt` | Finds the shuttle in three frames at a time (TrackNetV2-style, trained from scratch) | NYCU Shuttlecock Trajectory Dataset, 20 professional matches | F1 0.937 on broadcast matches, 0.917 on amateur matches |
| `shot_video_best.pt` | Names the shot, one of 8 types, from 16 crops of the hitter (R(2+1)D-18, Kinetics-400 pre-trained) | ShuttleSet strokes, 28 professional matches | Macro-F1 0.746, accuracy 0.787 |

## Limits

- Singles only, filmed from behind the court. Doubles and side views were never tried.
- The shot model's score uses hand-labelled hit times. The project's pipeline no longer uses it: a 1 MB model that reads the tracked movement does better (macro-F1 0.850, accuracy 0.872). That one and the model that finds the hits (F1 0.974) come with [the code](https://github.com/Alb138/badminton-rally-analyzer).
- Push/rush and drive are the shot model's weakest types.

Full tables: [`docs/results`](https://github.com/Alb138/badminton-rally-analyzer/tree/main/docs/results).

## Data and licence

The weights are released under AGPL-3.0, like the code. The training datasets keep their own terms and are not included.
