# What a computer can and can't see in a badminton rally

This project takes a video of one singles rally and returns the shuttle's path, where each player moved, and which shots were played. This page is the short version of what was built and what was learned. Every number links to the page it comes from.

![A rally with the shuttle, both players and the shots marked](demo.gif)

**See it:** [dashboard](https://alb138-badminton-rally-analyzer-dashboardapp-0jcbo0.streamlit.app/) · **Code:** [GitHub](https://github.com/Alb138/badminton-rally-analyzer)

## The problem

A shuttle in a broadcast video is a few pixels wide, often blurred, and sometimes hidden behind a player. One of the two players is much further from the camera than the other. And many shots differ in where the shuttle goes, not in how the player swings.

So the work was split into parts that can each be measured alone: find the shuttle, find the players, find the moments of contact, name the shot.

## What was built

**A shuttle tracker, trained from scratch.** Two approaches were compared on matches neither had seen: a detector that looks at one frame at a time, and a network that looks at three frames together. Three frames won clearly, with an F1 of 0.937 against 0.785 on broadcast matches. That is level with a published pretrained tracker (0.932), and about 8 times faster. On amateur footage from a new hall, the single-frame detector collapsed to 0.113 while the three-frame model kept 0.917. ([tracking](results/tracking.md))

**A shot classifier.** Three approaches: one sees only the hitter's skeleton, one sees video crops of the hitter, and one sees no picture at all, only how the tracked shuttle and both players move. Across 8 shot types on 6 held-out matches, the skeleton was right 69% of the time, video 79%, and movement 87%. ([shots](results/shots.md))

**A hit finder.** A small model reads the shuttle's path and both players' movements, and says when each player hits. It finds 97% of hits on the test matches and gives 99.6% of those to the right player. ([hits](results/hits.md))

**A one-page report** for each rally, and an app around it all.

Separately, hand labels from 44 professional matches were used to ask how points are won. About a third of rallies end in a winner; nearly all the others end in an error. Serving gives no clear edge. ([analysis](results/shuttleset_analysis.md))

## What went wrong, and what it taught

**The weakest link wasn't a model.** The first two trained models scored well on their own, but the simple rule between them found only 60% of hits. A shot whose hit isn't found never reaches the classifier. Measuring the whole chain, not just the parts, is what showed this.

**An average hid the worst case.** Watching the example rallies, some smashes were clearly missing. Counted by shot type, the rule found only 26% of smashes. It looked for sharp turns, and a smash hardly turns the shuttle: it was already falling, and just falls much faster. Adding that jump in speed and tuning the rule on validation matches took smashes to 86% and all hits to 85% on the test matches. Replacing the rule with a small trained model took them to 99% and 97%. ([hits](results/hits.md))

**The bigger model lost.** The video model is 125 MB and took about four hours to train on a cloud GPU. The movement model is 1 MB, trains in minutes on a laptop, and is better on all six test matches. A shot is named mostly for where the shuttle goes, and the video crops followed the player. It called 44 of 324 clears a smash, though one flies high and the other steeply down; the movement model does that once. ([shots](results/shots.md))

**A score that looked too good.** The first trial of that model scored so high that the next step was trying to break it. The clips turned out to be cut at a set time around the labelled hits, so part of the score came from reading the clip's edges. Training on randomly cut clips removed the shortcut, and the model held up.

**A default setting hid the far player.** While choosing examples for the demo, one far player was in plain view but found in only 43% of frames. The player detector was shrinking every frame to 640 pixels. At full size, the share of labelled hits where the far player was found went from 83.4% to 99.1%, and the share of found hits credited to the right player went from 87% to 91%. I noticed the problem on a test clip and first tried larger sizes on a few test frames. The size itself was then chosen on 41 validation rallies, and the full test matches were measured again. ([positions](results/positions.md), [hits](results/hits.md))

**Some errors are disagreements.** Far players are placed 0.75 m further back than their hand labels. Part of that is real error, but the labels usually mark one foot, while this project uses the midpoint between the ankles.

**A loader bug cost accuracy quietly.** During training, every pass over the data reused the first pass's random settings, so the models saw less variety than intended. Nothing crashed. Once it was found and fixed, both shot models were retrained, and both improved. ([notes](results/shots.md))

## How the numbers were kept honest

- Matches were split into training, validation and test before any training. No match appears in two groups.
- Choices were made on validation matches, and test matches were for the final score. There are three exceptions. The frame size above was first tried on a few test frames. And the missing smashes were counted on the test matches, though the fix was chosen on validation matches only. The hit model was scored on them a second time after a small fix, which left its score the same.
- The demo's example rallies were chosen by a length rule set in advance, not by how good they look.
- Differences in the match analysis come with 95% intervals from resampling whole matches. If an interval includes zero, the page says "no clear difference".

## What's next

1. **Footage that isn't professional.** The hit and shot models learned from broadcast matches only. A few labelled rallies filmed on a phone would show how much they lose there.
2. **A better far-player position**, using the foot nearest the floor instead of the ankles' midpoint.
3. **Finding the court corners automatically**, so nobody has to click them.
