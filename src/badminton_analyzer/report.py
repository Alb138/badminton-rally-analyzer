"""One-page picture of a rally: how each player moved, and the shots that were found.

Movement comes first because player positions are the pipeline's reliable part. Shots are always called
"found", since many are missed.
"""
import textwrap
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from badminton_analyzer.analytics.charts import (
    DENSITY, ENDING_COLOURS, GRID, SHOT_NAMES, SURFACE, TEXT, TEXT_2, draw_half_court,
)
from badminton_analyzer.court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M
from badminton_analyzer.schema import PLAYER_IDS

LOW_COVERAGE = 0.9  # seen in fewer frames than this: distance only counts movement between seen frames
BARELY_SEEN = 0.1  # below this a distance would mean nothing
CELL_M = 0.5  # about the typical position error, so finer cells would show noise
# Shares of labelled hits found on the ShuttleSet test matches: docs/results/hits.md.
HITS_FOUND = {"all": 0.58, "near": 0.70, "far": 0.49}
# Median distance between found and labelled positions on the same matches: docs/results/positions.md.
POSITION_ERROR_M = {"near": 0.51, "far": 0.85}
# Orange and blue, as in the annotated video, in the shades 4a's palette check passed on white.
PLAYER_COLOUR = {"near": ENDING_COLOURS["out"], "far": ENDING_COLOURS["winner"]}
TIME_SPENT = {"near": LinearSegmentedColormap.from_list(
    "near", [SURFACE, "#fde0d0", "#f9b48f", PLAYER_COLOUR["near"], "#b84a12", "#742b06"]), "far": DENSITY}
PLAYER_NAMES = {"near": "Near player", "far": "Far player"}
ROOM_X, ROOM_BACK = 1.0, 2.5  # metres shown beyond the lines, a little more than the pipeline's court margins
LABEL_PT = 8


def player_lines(player: dict) -> list[str]:
    seen = player["detected_frac"]
    if not seen:
        return ["Not seen in this clip"]
    if seen < BARELY_SEEN:
        return ["Barely seen in this clip"]
    doubt = ", probably too low" if seen < LOW_COVERAGE else ""
    return [f"About {player['distance_m']:.0f} m covered{doubt}", f"Seen in {seen:.0%} of frames"]


def shot_summary(counts: dict[str, int]) -> str:
    parts = [f"{n} of unknown type" if shot == "unknown" else f"{n} {SHOT_NAMES.get(shot, shot)}"
             for shot, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ", ".join(parts) or "none"


def stagger(starts: Sequence[float], widths: Sequence[float]) -> list[int]:
    """The lowest level for each label (in order of start) where it covers no earlier label."""
    ends: list[float] = []  # where the last label on each level ends
    levels = []
    for start, width in zip(starts, widths):
        level = next((i for i, end in enumerate(ends) if end <= start), len(ends))
        if level == len(ends):
            ends.append(0.0)
        ends[level] = start + width
        levels.append(level)
    return levels


def _density(frames: pd.DataFrame, pid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Share of the player's seen frames in each cell of their half, with the cell edges."""
    seen = frames[frames[f"{pid}_detected"]]
    if seen.empty:
        return None
    xs = np.arange(-ROOM_X, COURT_WIDTH_M + ROOM_X + CELL_M, CELL_M)
    ys = np.arange(-ROOM_BACK, NET_Y_M + CELL_M, CELL_M)
    ys = np.sort(COURT_LENGTH_M - ys) if pid == "near" else ys
    counts, _, _ = np.histogram2d(seen[f"{pid}_court_x"], seen[f"{pid}_court_y"], bins=[xs, ys])
    return xs, ys, counts.T / len(seen)


def _draw_map(ax, pid: str, density, vmax: float, shots: pd.DataFrame, player: dict) -> None:
    if density is not None:
        xs, ys, share = density
        ax.pcolormesh(xs, ys, share, cmap=TIME_SPENT[pid], vmin=0, vmax=vmax)
    draw_half_court(ax, near=pid == "near")
    mine = shots[shots["hitter"] == pid]
    ax.scatter(mine["hitter_court_x"], mine["hitter_court_y"], s=34, facecolor=SURFACE, edgecolor=TEXT, linewidth=1.3,
               zorder=5)
    ax.set_xlim(-ROOM_X, COURT_WIDTH_M + ROOM_X)
    ax.set_ylim(*((COURT_LENGTH_M + ROOM_BACK, NET_Y_M - 0.6) if pid == "near" else (NET_Y_M + 0.6, -ROOM_BACK)))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(PLAYER_NAMES[pid], fontsize=11, fontweight="bold", color=TEXT)
    ax.set_xlabel("\n".join(player_lines(player)), fontsize=9.5)


def _draw_timeline(ax, shots: list[dict], duration: float, axis_width_in: float) -> None:
    per_second = axis_width_in * 72 / duration  # points along the axis
    top = 0.0
    for pid in PLAYER_IDS:  # near at the bottom, far above it, as in the video
        mine = [s for s in shots if s["hitter"] == pid]
        names = ["?" if s["shot_type"] == "unknown" else SHOT_NAMES.get(s["shot_type"], s["shot_type"]) for s in mine]
        widths = [(len(name) * 0.62 + 0.8) * LABEL_PT / per_second for name in names]
        levels = stagger([s["time_s"] - w / 2 for s, w in zip(mine, widths)], widths)
        base = top
        ax.axhline(base, color=GRID, linewidth=1.5, zorder=1)
        ax.scatter([s["time_s"] for s in mine], [base] * len(mine), s=38, color=PLAYER_COLOUR[pid], edgecolor=SURFACE,
                   linewidth=1.2, zorder=3)
        for s, name, level in zip(mine, names, levels):
            y = base + 0.28 + 0.3 * level
            if level:
                ax.plot([s["time_s"]] * 2, [base, y], color=GRID, linewidth=1, zorder=1)
            ax.text(s["time_s"], y, name, ha="center", va="bottom", fontsize=LABEL_PT, color=TEXT,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.5})
        ax.text(-0.015, base, PLAYER_NAMES[pid].split()[0], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=9, color=TEXT)
        top = base + 0.95 + 0.3 * max(levels, default=0)
    if not shots:
        ax.text(0.5, 0.45, "No shots found", transform=ax.get_yaxis_transform(), ha="center", va="center",
                color=TEXT_2)  # between the two players' lines
    ax.set_xlim(0, duration)
    ax.set_ylim(-0.3, top)
    ax.set_yticks([])
    ax.set_xlabel("Seconds into the clip", fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def build_figure(frames: pd.DataFrame, shots: pd.DataFrame, stats: dict) -> Figure:
    fig = Figure(figsize=(8, 8.6), facecolor=SURFACE)  # not pyplot: the app draws from worker threads
    near, far = fig.add_axes([0.06, 0.40, 0.42, 0.47]), fig.add_axes([0.52, 0.40, 0.42, 0.47])
    line = fig.add_axes([0.09, 0.145, 0.87, 0.15])
    duration = stats["duration_s"] or 0.0
    found = f"{stats['n_shots']} shot{'' if stats['n_shots'] == 1 else 's'} found"
    fig.text(0.06, 0.955, "Rally report", fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.925, f"{duration:.1f} s, {found}", fontsize=11, color=TEXT_2)
    maps = {pid: _density(frames, pid) for pid in PLAYER_IDS}
    vmax = max((float(m[2].max()) for m in maps.values() if m is not None), default=1.0)  # one scale for both
    for ax, pid in zip((near, far), PLAYER_IDS):
        _draw_map(ax, pid, maps[pid], vmax, shots, stats["players"][pid])
    fig.text(0.5, 0.325, "Darker: more time spent there.  Circles: where a found shot was hit from.", ha="center",
             fontsize=8.5, color=TEXT_2)
    fig.text(0.06, 0.29, "Shots found, over time", fontsize=11, fontweight="bold", color=TEXT)
    _draw_timeline(line, stats["shots"], duration or 1.0, 0.87 * 8)
    note = (f"Shots found: {shot_summary(stats['shot_counts'])}. On professional test matches the pipeline finds "
            f"{HITS_FOUND['all']:.0%} of shots ({HITS_FOUND['near']:.0%} of the near player's, "
            f"{HITS_FOUND['far']:.0%} of the far player's), so this rally probably had more, and some "
            f"shot types and hitters may be wrong. On the same matches, positions are typically "
            f"{POSITION_ERROR_M['near']:.2f} m from hand labels for the near player and "
            f"{POSITION_ERROR_M['far']:.2f} m for the far one, who tends to be drawn too far back. "
            f"Distances are estimates.")
    fig.text(0.06, 0.085, textwrap.fill(note, 118), fontsize=8.5, color=TEXT_2, va="top")
    return fig


def draw_report(frames: pd.DataFrame, shots: pd.DataFrame, stats: dict, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    build_figure(frames, shots, stats).savefig(out, dpi=150, facecolor=SURFACE)
    return out
