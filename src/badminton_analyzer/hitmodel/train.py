"""Training the hit model on saved frames tables (scripts/eval_hits.py run --tables) and ShuttleSet's labelled hits."""
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from badminton_analyzer.hit_eval import match_hits, table_path
from badminton_analyzer.hitmodel.features import Track, features, track_from_frames
from badminton_analyzer.hitmodel.model import HitModelParams, HitNet, likelihoods, peaks
from badminton_analyzer.court import COURT_WIDTH_M
from badminton_analyzer.schema import PLAYER_IDS

SPREAD = 1.5  # frames around a labelled hit that still count as partly right


@dataclass(frozen=True)
class Rally:
    match_id: str
    track: Track
    hits: list[int]  # rows of the track
    sides: list[str]  # near, far or ? (unknown)
    strokes: list[tuple[str, str]] = field(default_factory=list)  # (ShuttleSet's id, shot type) per hit, to train shot names


def load_rallies(folder: Path) -> list[Rally]:
    """Every rally of one ``eval_hits.py run --tables`` folder: hits_eval.csv and tables/."""
    out = []
    rows = pd.read_csv(Path(folder) / "hits_eval.csv", dtype=str, keep_default_na=False)
    for r in rows[rows["error"] == ""].itertuples():
        t = pd.read_parquet(table_path(Path(folder) / "tables", r.match_id, r.set_id, r.rally))
        track = track_from_frames(t, float(t["fps"].iloc[0]), int(t["height"].iloc[0]))
        out.append(Rally(r.match_id, track, [int(f) // track.step for f in r.true_frames.split()], r.true_sides.split()))
    return out


def cut(r: Rally, start: int, end: int) -> Rally:
    t = r.track
    keep = [i for i, h in enumerate(r.hits) if start <= h < end]
    track = replace(t, visible=t.visible[start:end], shuttle=t.shuttle[start:end], boxes=t.boxes[start:end],
                    found=t.found[start:end], arms=t.arms[start:end], court=t.court[start:end])
    return Rally(r.match_id, track, [r.hits[i] - start for i in keep], [r.sides[i] for i in keep],
                 [r.strokes[i] for i in keep] if r.strokes else [])


def between_first_and_last(r: Rally, rng: np.random.Generator) -> Rally | None:
    """The rally cut at random between its first two and its last two hits. ShuttleSet's clips start and end at a
    set time from the first and last labelled hit, which a clip from somewhere else doesn't."""
    h = r.hits
    if len(h) < 5:
        return None
    start = int(rng.integers(h[0] + 6, max(h[1] - 5, h[0] + 7)))
    end = int(rng.integers(h[-2] + 6, max(h[-1] - 5, h[-2] + 7)))
    return cut(r, start, end) if end - start > 40 else None


def _mirrored(t: Track) -> Track:
    boxes = t.boxes[..., [2, 1, 0, 3]] * np.array([-1, 1, -1, 1], np.float32)
    flip = np.array([-1, 1], np.float32)
    court = t.court * flip + np.array([COURT_WIDTH_M, 0], np.float32)
    return replace(t, shuttle=t.shuttle * flip, boxes=boxes, arms=t.arms[:, :, [1, 0, 3, 2, 5, 4]] * flip, court=court)


def augment(r: Rally, rng: np.random.Generator) -> Rally:
    """A changed copy: starts and ends elsewhere, mirrored, nearer or further, a shuttle lost more often, less exact."""
    n = len(r.track.visible)
    if n > 60 and rng.random() < 0.7:
        r = cut(r, int(rng.integers(0, n // 3)), int(rng.integers(n - n // 3, n + 1)))
        n = len(r.track.visible)
    t = r.track
    if rng.random() < 0.5:
        t = _mirrored(t)
    visible, shuttle = t.visible.copy(), t.shuttle
    if rng.random() < 0.5:
        for _ in range(rng.integers(1, 6)):
            a = int(rng.integers(0, n))
            visible[a:a + int(rng.integers(2, 14))] = False
    if rng.random() < 0.5:
        shuttle = shuttle + rng.normal(0, 0.0015, shuttle.shape).astype(np.float32)
    zoom = np.float32(rng.uniform(0.8, 1.2) if rng.random() < 0.5 else 1.0)
    return replace(r, track=replace(t, visible=visible, shuttle=shuttle * zoom, boxes=t.boxes * zoom, arms=t.arms * zoom))


def target(r: Rally) -> tuple[np.ndarray, np.ndarray]:
    """(2, frames) with a small bump at each hit of each player, and a weight that skips hits of an unknown player."""
    n = len(r.track.visible)
    y, weight, frames = np.zeros((2, n), np.float32), np.ones(n, np.float32), np.arange(n)
    for h, side in zip(r.hits, r.sides):
        if side in PLAYER_IDS:
            j = PLAYER_IDS.index(side)
            y[j] = np.maximum(y[j], np.exp(-0.5 * ((frames - h) / SPREAD) ** 2))
        else:
            weight[max(0, h - 6):h + 7] = 0
    return y, weight


def _batch(rallies: list[Rally], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    longest = max(len(r.track.visible) for r in rallies)
    items = []
    for r in rallies:
        y, weight = target(r)
        items.append((features(r.track), y, weight, np.ones(len(weight), np.float32)))
    return tuple(torch.from_numpy(np.stack([np.pad(i[k], [(0, 0)] * (i[k].ndim - 1) + [(0, longest - i[k].shape[-1])])
                                            for i in items])).to(device) for k in range(4))


def fit(rallies: list[Rally], epochs: int = 16, batch: int = 16, lr: float = 3e-3, seed: int = 0,
        device: str = "cpu", progress=None) -> HitNet:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = HitNet().to(device)
    n = len(rallies) // batch
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n + 1)
    lengths = np.array([len(r.track.visible) for r in rallies])
    for epoch in range(epochs):
        net.train()
        order = np.argsort(lengths + rng.normal(0, 40, len(rallies)))[:n * batch].reshape(n, batch)  # alike lengths together
        total = 0.0
        for rows in rng.permutation(order):
            x, y, weight, real = _batch([augment(rallies[i], rng) for i in rows], device)
            loss = F.binary_cross_entropy_with_logits(net(x), y, reduction="none") * (1 + 4 * y) * (weight * real)[:, None]
            loss = loss.sum() / (2 * real.sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.item()
        if progress:
            progress(f"epoch {epoch + 1}/{epochs}: loss {total / n:.4f}")
    return net.eval()


def score(rallies: list[Rally], found: list[np.ndarray], threshold: float, min_gap_s: float, tolerance: int = 5,
          same_player_s: float = HitModelParams.same_player_s) -> dict:
    tp = fp = fn = right = known = 0
    for r, p in zip(rallies, found):
        hits = peaks(p, threshold, max(1, round(min_gap_s * r.track.fps)), round(same_player_s * r.track.fps))
        a, b, c, pairs = match_hits([h for h, _ in hits], r.hits, tolerance)
        tp, fp, fn = tp + a, fp + b, fn + c
        who, side = dict(hits), dict(zip(r.hits, r.sides))
        for h, t in pairs:
            if side[t] in PLAYER_IDS:
                known += 1
                right += who[h] == side[t]
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "hitter_accuracy": right / max(known, 1)}


def likelihoods_of(net: HitNet, rallies: list[Rally], device: str = "cpu") -> list[np.ndarray]:
    return [likelihoods(net, features(r.track), device) for r in rallies]
