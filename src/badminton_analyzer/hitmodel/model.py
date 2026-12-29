"""The hit model: for every frame, how likely it is that the near or the far player is hitting the shuttle."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from badminton_analyzer.hitmodel.features import N_FEATURES, features, track_from_frames
from badminton_analyzer.schema import PLAYER_IDS

WEIGHTS = Path(__file__).with_name("hit_model.pt")


class HitNet(nn.Module):
    """1D convolutions with growing reach: each frame's answer uses about two seconds on either side."""

    def __init__(self, width: int = 64, dropout: float = 0.2):
        super().__init__()
        self.enter = nn.Conv1d(N_FEATURES, width, 5, padding=2)
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.GroupNorm(8, width), nn.GELU(), nn.Conv1d(width, width, 5, padding=2 * d, dilation=d),
            nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(dropout), nn.Conv1d(width, width, 1)) for d in (1, 2, 4, 8, 16)])
        self.leave = nn.Conv1d(width, len(PLAYER_IDS), 1)
        nn.init.constant_(self.leave.bias, -3.0)  # hits are rare

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enter(x)
        for block in self.blocks:
            x = x + block(x)
        return self.leave(x)


def save_model(net: HitNet, path: Path, **about) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_kind": "hits", "model": {k: v.cpu() for k, v in net.state_dict().items()}, **about}, path)


@lru_cache(maxsize=2)
def load_model(path: str) -> HitNet:
    if not Path(path).is_file():
        raise FileNotFoundError(f"hit model weights not found: {path} (train with scripts/train_hits.py, see "
                                "docs/training.md, or use the rule: hits.kind: rule in the config)")
    state = torch.load(path, map_location="cpu", weights_only=True)  # tensors and plain values only
    if state.get("model_kind") != "hits":
        raise ValueError(f"{path} is not a hit model")
    net = HitNet()
    net.load_state_dict(state["model"])
    return net.eval()


@dataclass(frozen=True)
class HitModelParams:
    weights: str = ""  # "": the ones that come with the package
    threshold: float = 0.35  # how sure to be; chosen on validation matches (docs/results/hits.md)
    min_gap_s: float = 0.33  # of hits closer together than this, only the surest is kept
    same_player_s: float = 0.5  # the same for two hits in a row by one player, who can't hit again before a return


@torch.no_grad()
def likelihoods(net: HitNet, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    return torch.sigmoid(net(torch.from_numpy(x)[None].to(device)))[0].cpu().numpy()


def peaks(p: np.ndarray, threshold: float, min_gap: int, same_player: int = 0) -> list[tuple[int, str]]:
    """(row, hitter) of each hit in order of time. Of hits closer than ``min_gap`` rows, and of two in a row by one
    player within ``same_player`` rows, only the surest is kept."""
    best = p.max(axis=0)
    kept: list[int] = []
    for i in np.argsort(-best, kind="stable"):
        if best[i] < threshold:
            break
        if all(abs(i - j) >= min_gap for j in kept):
            kept.append(int(i))
    hits: list[tuple[int, str]] = []
    for hit in ((i, PLAYER_IDS[int(p[:, i].argmax())]) for i in sorted(kept)):
        if hits and hits[-1][1] == hit[1] and hit[0] - hits[-1][0] <= same_player:
            if best[hit[0]] > best[hits[-1][0]]:
                hits[-1] = hit
        else:
            hits.append(hit)
    return hits


def find_hits_with_model(frames: pd.DataFrame, fps: float, frame_height: int, params: HitModelParams) -> pd.DataFrame:
    # On the CPU: the model is small enough to need about a hundredth of a second for a rally.
    track = track_from_frames(frames, fps, frame_height)
    p = likelihoods(load_model(str(params.weights or WEIGHTS)), features(track))
    hits = peaks(p, params.threshold, max(1, round(params.min_gap_s * track.fps)), round(params.same_player_s * track.fps))
    return pd.DataFrame({"hit_frame": np.array([frames["frame"].iloc[i * track.step] for i, _ in hits], dtype=np.int64),
                         "hitter": pd.Series([h for _, h in hits], dtype="object")})
