"""The shot namer: which of 8 shots a hit was, from how the shuttle and both players move around it.

It reads the same tracking tables as the hit model and never looks at the picture. What tells shots apart is mostly
where the shuttle goes next, which crops of the hitter barely show.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from badminton_analyzer.court import COURT_WIDTH_M, NET_Y_M
from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.hitmodel.features import N_FEATURES, SPEED_STEPS, Track, features

WEIGHTS = Path(__file__).with_name("shot_model.pt")
UNKNOWN = "unknown"
AT_HIT = 24  # the window's rows at 30 per second: 0.8 s before the hit to 1.6 s after
WINDOW = 73
SHUTTLE = 2 + 4 * len(SPEED_STEPS)  # the first features are the shuttle's own movement; then come the near and far player's
PLAYER = (N_FEATURES - SHUTTLE) // 2
N_CHANNELS = N_FEATURES + 4 + 2  # and both court positions, whether the clip covers the moment, and which side hits


def shot_windows(t: Track, hits: list[tuple[int, str]]) -> np.ndarray:
    """(hits, N_CHANNELS, WINDOW): what happens around each (row, hitter), the hitter's part before the opponent's."""
    if not hits:
        return np.zeros((0, N_CHANNELS, WINDOW), np.float32)
    n = len(t.visible)
    half = COURT_WIDTH_M / 2
    court = np.clip(np.nan_to_num((t.court - [half, NET_Y_M]) / [half, NET_Y_M]), -2, 2)
    court[:, 1, 1] *= -1  # both players' distance from the net, not from the far baseline
    x = np.concatenate([features(t), court.reshape(n, 4).T.astype(np.float32)])
    parts = {"near": np.arange(N_FEATURES + 4)}
    shuttle, near, far = np.split(parts["near"][:N_FEATURES], [SHUTTLE, SHUTTLE + PLAYER])
    parts["far"] = np.concatenate([shuttle, far, near, N_FEATURES + np.array([2, 3, 0, 1])])
    out = []
    for row, hitter in hits:
        at = np.round(row + (np.arange(WINDOW) - AT_HIT) * t.fps / 30).astype(int)
        inside = (at >= 0) & (at < n)
        seen = x[parts[hitter]][:, np.clip(at, 0, n - 1)] * inside
        out.append(np.concatenate([seen, inside[None], np.full((1, WINDOW), hitter == "near")]).astype(np.float32))
    return np.stack(out)


class PathNet(nn.Module):
    """1D convolutions over the window, then its average, its peak, the hit itself and what comes just after and later."""

    def __init__(self, width: int = 96, dropout: float = 0.3):
        super().__init__()
        self.enter = nn.Conv1d(N_CHANNELS, width, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.GroupNorm(8, width), nn.GELU(), nn.Conv1d(width, width, 5, padding=2 * d, dilation=d),
            nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(dropout), nn.Conv1d(width, width, 1)) for d in (1, 2, 4, 8)])
        self.leave = nn.Sequential(nn.LayerNorm(width * 5), nn.Dropout(0.4), nn.Linear(width * 5, len(MERGED_CLASSES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enter(x)
        for block in self.blocks:
            x = x + block(x)
        soon, later = x[..., AT_HIT + 6:AT_HIT + 18].mean(2), x[..., AT_HIT + 18:].mean(2)
        return self.leave(torch.cat([x.mean(2), x.amax(2), x[..., AT_HIT], soon, later], dim=1))


def save_model(net: PathNet, path: Path, **about) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_kind": "shot_paths", "classes": list(MERGED_CLASSES),
                "model": {k: v.cpu() for k, v in net.state_dict().items()}, **about}, path)


@lru_cache(maxsize=2)
def load_model(path: str) -> PathNet:
    if not Path(path).is_file():
        raise FileNotFoundError(f"shot model weights not found: {path} (train with scripts/train_shot_paths.py, see "
                                "docs/training.md, or set shots.kind: unknown in the config)")
    state = torch.load(path, map_location="cpu", weights_only=True)  # tensors and plain values only
    if state.get("model_kind") != "shot_paths" or state.get("classes") != list(MERGED_CLASSES):
        raise ValueError(f"{path} is not a shot model that reads paths")
    net = PathNet()
    net.load_state_dict(state["model"])
    return net.eval()


@torch.no_grad()
def probabilities(net: PathNet, windows: np.ndarray, device: str = "cpu") -> np.ndarray:
    """(hits, 8 shot types)"""
    parts = [torch.softmax(net(torch.from_numpy(windows[i:i + 1024]).to(device)), 1).cpu().numpy()
             for i in range(0, len(windows), 1024)]
    return np.concatenate(parts) if parts else np.zeros((0, len(MERGED_CLASSES)), np.float32)


def name_shots(net: PathNet, t: Track, hits: list[tuple[int, str]]) -> list[str]:
    """One shot type per (row, hitter); unknown when the shuttle was never seen around the hit."""
    windows = shot_windows(t, hits)
    names = [MERGED_CLASSES[k] for k in probabilities(net, windows).argmax(axis=1)]
    return [name if w[0].any() else UNKNOWN for name, w in zip(names, windows)]
