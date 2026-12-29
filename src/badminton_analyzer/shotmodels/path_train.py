"""Training the shot namer on saved frames tables (scripts/eval_hits.py run --tables) and ShuttleSet's shot labels."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.hit_eval import match_hits
from badminton_analyzer.hitmodel.train import Rally, augment, load_rallies
from badminton_analyzer.schema import PLAYER_IDS
from badminton_analyzer.shotmodels.metrics import macro_f1
from badminton_analyzer.shotmodels.path_model import PathNet, name_shots, shot_windows

JITTER = 2  # rows: the hit model is this close to the labelled moment for 93% of hits


def stroke_table(strokes: pd.DataFrame, class_map: dict[str, str]) -> dict[tuple[str, str, int], list[tuple[str, str]]]:
    """(match, set, rally) -> (ShuttleSet's id, shot type) of each stroke, in order of time."""
    out: dict = {}
    s = strokes.sort_values(["match_id", "set_id", "rally", "frame_num"], kind="stable")
    for m, st, r, b, kind in zip(s["match_id"], s["set_id"], s["rally"], s["ball_round"], s["type"].astype(str)):
        out.setdefault((m, st, int(r)), []).append((f"{m}|{st}|{int(r)}|{int(b)}", class_map[kind]))
    return out


def load_named_rallies(folder: Path, table: dict) -> list[Rally]:
    """The rallies of one ``eval_hits.py run --tables`` folder, with the shot type of every labelled hit."""
    rows = pd.read_csv(Path(folder) / "hits_eval.csv", dtype=str, keep_default_na=False)
    rows = rows[rows["error"] == ""]
    out = []
    for r, m, s, n in zip(load_rallies(folder), rows["match_id"], rows["set_id"], rows["rally"]):
        named = table[(m, s, int(n))]
        if len(named) != len(r.hits):
            raise ValueError(f"{m} {s} rally {n}: {len(r.hits)} hits but {len(named)} labelled strokes")
        out.append(replace(r, strokes=named))
    return out


def examples(r: Rally, move: np.ndarray | None = None) -> tuple[np.ndarray, list[int], list[str]]:
    """Windows, labels and ids of a rally's strokes with a known shot type and hitter; ``move`` shifts each hit."""
    keep = [i for i, (_, kind) in enumerate(r.strokes) if kind in MERGED_CLASSES and r.sides[i] in PLAYER_IDS]
    at = [(r.hits[i] + (int(move[i]) if move is not None else 0), r.sides[i]) for i in keep]
    return shot_windows(r.track, at), [MERGED_CLASSES.index(r.strokes[i][1]) for i in keep], [r.strokes[i][0] for i in keep]


def all_examples(rallies: list[Rally]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    parts = [examples(r) for r in rallies]
    return np.concatenate([p[0] for p in parts]), np.array([k for p in parts for k in p[1]]), [i for p in parts for i in p[2]]


def fit(rallies: list[Rally], epochs: int = 16, batch: int = 16, lr: float = 2e-3, seed: int = 0, device: str = "cpu",
        progress=None) -> PathNet:
    """``batch`` counts rallies. ``progress`` gets (epoch, mean loss, model) after each epoch."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = PathNet().to(device)
    kinds = [MERGED_CLASSES.index(k) for r in rallies for (_, k), s in zip(r.strokes, r.sides) if k in MERGED_CLASSES and s in PLAYER_IDS]
    counts = np.maximum(np.bincount(kinds, minlength=len(MERGED_CLASSES)), 1)
    weight = torch.tensor(np.sqrt(len(kinds) / len(MERGED_CLASSES) / counts), dtype=torch.float32, device=device)  # rare shots count more
    n = len(rallies) // batch
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n + 1)
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for rows in rng.permutation(len(rallies))[:n * batch].reshape(n, batch):
            changed = [augment(rallies[i], rng) for i in rows]
            parts = [examples(r, rng.integers(-JITTER, JITTER + 1, len(r.hits))) for r in changed]
            x, y = np.concatenate([p[0] for p in parts]), np.array([k for p in parts for k in p[1]], np.int64)
            if len(y) < 2:
                continue
            loss = F.cross_entropy(net(torch.from_numpy(x).to(device)), torch.from_numpy(y).to(device), weight=weight, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.item()
        if progress:
            progress(epoch + 1, total / n, net.eval())
    return net.eval()


def whole_chain(rallies: list, found: pd.DataFrame, net, tolerance: int = 5) -> dict:
    """Shots named at the hits the pipeline found, against every labelled stroke with a known type (whoever hit it)."""
    truth, said, strokes = [], [], 0
    for r, f in zip(rallies, found.itertuples()):
        rows = [int(x) // r.track.step for x in f.pred_frames.split()]
        names = dict(zip(rows, name_shots(net, r.track, list(zip(rows, f.pred_hitters.split())))))
        kind = {h: k for h, (_, k) in zip(r.hits, r.strokes)}
        strokes += sum(k in MERGED_CLASSES for _, k in r.strokes)
        for row, h in match_hits(rows, r.hits, tolerance)[3]:
            if kind[h] in MERGED_CLASSES:
                truth.append(MERGED_CLASSES.index(kind[h]))
                said.append(MERGED_CLASSES.index(names[row]) if names[row] in MERGED_CLASSES else -1)
    y, p = np.array(truth), np.array(said)
    return {"labelled_strokes": strokes, "found": len(y), "named_right": int((y == p).sum()),
            "accuracy_of_found": round(float((y == p).mean()), 4), "macro_f1_of_found": round(macro_f1(y[p >= 0], p[p >= 0], len(MERGED_CLASSES)), 4),
            "found_and_named_right": round(float((y == p).sum() / strokes), 4)}
