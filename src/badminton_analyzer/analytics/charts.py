"""Charts for the ShuttleSet analysis: one PNG per question.

Colours were checked for colour-blind separation with a palette validator. Each category keeps one colour
in every chart: rally endings (winner, out, net, short), winners against errors, and the two players. The
page's tables carry every plotted value, since some colours are light on white.
"""
from functools import wraps
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

from badminton_analyzer.analytics.tables import ENDINGS  # noqa: E402
from badminton_analyzer.court import (  # noqa: E402
    COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M, SHORT_SERVICE_FROM_NET_M, SINGLES_WIDTH_M,
)
from badminton_analyzer.data.shuttleset import MERGED_CLASSES  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID, NEUTRAL, OTHER = "#ffffff", "#191919", "#666666", "#e6e6e6", "#404040", "#b3b3b3"
ENDING_COLOURS = {"winner": "#257de0", "out": "#f47230", "net": "#00b894", "short": "#f2a600", "other": OTHER}
WINNER_COLOUR, ERROR_COLOUR = ENDING_COLOURS["winner"], ENDING_COLOURS["out"]
PLAYER_COLOURS = ("#6a4ce2", "#008a17")
DENSITY = LinearSegmentedColormap.from_list(
    "landing", [SURFACE, "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
EVENT_NAMES = {"MS": "Men's singles", "WS": "Women's singles"}
ENDING_NAMES = {"winner": "winner", "out": "out", "net": "into the net", "short": "short of the net",
                "other": "other"}
SHOT_NAMES = {s: s.replace("push_rush", "push/rush") for s in MERGED_CLASSES}
DOUBLES_LONG_SERVICE_M = 0.76  # doubles long service line, from the back boundary line
LANDING_BIN_M = 0.25
# Label positions tried in turn (offset in points, alignment) until a label overlaps no earlier one.
LABEL_OFFSETS = ((5, 3, "left"), (5, -10, "left"), (-5, 3, "right"), (-5, -10, "right"),
                 (5, 12, "left"), (5, -19, "left"), (-5, 12, "right"), (-5, -19, "right"))

plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
                     "ytick.color": TEXT_2, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})


def _style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def percent_axis(axis, step: float) -> None:
    """Whole-percent tick labels at multiples of `step`, so no label is a rounded position."""
    axis.set_major_locator(MultipleLocator(step))
    axis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _or_no_data(plot):
    """Draw a "no data" panel when there is nothing to plot (a filter that left no matches)."""
    @wraps(plot)
    def wrapper(data, out: Path) -> Path:
        if len(data):
            return plot(data, out)
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "no data", ha="center", va="center", color=TEXT_2)
        ax.set_axis_off()
        return _save(fig, out)
    return wrapper


def _reference(ax, value: float, label: str, at_x: float) -> None:
    """A dashed horizontal reference line, named at data x `at_x` (chosen to sit clear of the marks)."""
    ax.axhline(value, color=TEXT_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(label, (at_x, value), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                color=TEXT_2, fontsize=8)


def label_points(ax, xs, ys, labels) -> list:
    """Name each point beside it, moving a label to the next free spot when it would cover an earlier one."""
    renderer = ax.figure.canvas.get_renderer()
    placed, texts = [], []
    for x, y, label in zip(xs, ys, labels):
        for i, (dx, dy, ha) in enumerate(LABEL_OFFSETS):
            text = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8,
                               color=TEXT)
            box = text.get_window_extent(renderer)
            if i == len(LABEL_OFFSETS) - 1 or not any(box.overlaps(b) for b in placed):
                break
            text.remove()
        placed.append(box)
        texts.append(text)
    return texts


def margin_legend_handles() -> list[Patch]:
    return [Patch(facecolor=ERROR_COLOUR, label="from the loser making more errors"),
            Patch(facecolor=WINNER_COLOUR, label="from the winner hitting more winners")]


@_or_no_data
def plot_endings(df: pd.DataFrame, out: Path) -> Path:
    """Q1: one stacked bar per event, split by how the rally ended."""
    events = list(dict.fromkeys(df.event))
    fig, ax = plt.subplots(figsize=(7.5, 0.7 + 0.6 * len(events)))
    for row, event in enumerate(events):
        left = 0.0
        part = df[df.event == event].set_index("ending")
        for ending in ENDINGS:
            share = float(part.loc[ending, "share"]) if ending in part.index else 0.0
            ax.barh(row, share, left=left, height=0.5, color=ENDING_COLOURS[ending], edgecolor=SURFACE,
                    linewidth=1.5, label=ENDING_NAMES[ending] if row == 0 else None)
            if share >= 0.06:
                ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center", color=TEXT, fontsize=8)
            left += share
    ax.set_yticks(range(len(events)), [f"{EVENT_NAMES.get(e, e)}\n({int(df[df.event == e].rallies.iloc[0]):,} rallies)"
                                       for e in events])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    percent_axis(ax.xaxis, 0.2)
    ax.set_xlabel("Share of rallies, by how they ended")
    _style(ax, "x")
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=8, handlelength=1)
    return _save(fig, out)


def _panels(n: int, width: float = 4.2, height: float = 3.6, sharey: bool = True):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), sharey=sharey, squeeze=False)
    return fig, list(axes[0])


@_or_no_data
def plot_risk_reward(df: pd.DataFrame, out: Path) -> Path:
    """Q2: per shot type, share ending the rally in the hitter's error (x) against outright winners (y)."""
    events = list(dict.fromkeys(df.event))
    fig, axes = _panels(len(events))
    top = float(max(df.win_high.max(), df.err_high.max())) * 1.1
    for ax, event in zip(axes, events):
        part = df[df.event == event]
        ax.errorbar(part.err, part.win, xerr=[part.err - part.err_low, part.err_high - part.err],
                    yerr=[part.win - part.win_low, part.win_high - part.win], fmt="none", ecolor=OTHER, elinewidth=1)
        ax.scatter(part.err, part.win, s=40, color=NEUTRAL, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.plot([0, top], [0, top], color=TEXT_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.annotate("as many winners as errors", (top, top), xytext=(-2, -10), textcoords="offset points",
                    ha="right", fontsize=8, color=TEXT_2)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        label_points(ax, part.err, part.win, [SHOT_NAMES.get(s, s) for s in part.shot])
        ax.set_title(EVENT_NAMES.get(event, event), loc="left", fontsize=9)
        ax.set_xlabel("Lost the rally by the hitter's error")
        percent_axis(ax.xaxis, 0.05)
        _style(ax, "both")
    axes[0].set_ylabel("Won the rally outright")
    percent_axis(axes[0].yaxis, 0.05)
    return _save(fig, out)


@_or_no_data
def plot_serve_advantage(df: pd.DataFrame, out: Path) -> Path:
    """Q3: the server's rally win rate by rally length, with a 50% no-edge line."""
    events = list(dict.fromkeys(df.event))
    fig, axes = _panels(len(events))
    for ax, event in zip(axes, events):
        part = df[(df.event == event) & (df.length != "all")]
        x = np.arange(len(part))
        ax.errorbar(x, part.server_win, yerr=[part.server_win - part.low, part.high - part.server_win], fmt="none",
                    ecolor=OTHER, elinewidth=1)
        ax.scatter(x, part.server_win, s=40, color=NEUTRAL, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        _reference(ax, 0.5, "50%: no edge", at_x=len(part) - 1.5)
        ax.set_xticks(x, [f"{k}\n({n:,})" for k, n in zip(part.length, part.rallies)])
        ax.set_title(EVENT_NAMES.get(event, event), loc="left", fontsize=9)
        ax.set_xlabel("Rally length in strokes (rallies)")
        _style(ax)
    axes[0].set_ylim(0.25, 0.75)
    axes[0].set_ylabel("Rallies won by the server")
    percent_axis(axes[0].yaxis, 0.1)
    return _save(fig, out)


def _surname(name: str) -> str:
    caps = [w for w in str(name).split() if w.isupper() and len(w) > 1]
    return caps[0] if caps else str(name).split()[-1]


@_or_no_data
def plot_margin(per_match: pd.DataFrame, out: Path) -> Path:
    """Q5: each match's point margin, split into more winners and fewer errors (either part can be negative)."""
    d = per_match.sort_values("margin").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 1 + 0.22 * len(d)))
    for row, r in d.iterrows():
        pos, neg = 0.0, 0.0
        for value, colour in ((r.from_errors, ERROR_COLOUR), (r.from_winners, WINNER_COLOUR)):
            start = pos if value >= 0 else neg
            ax.barh(row, value, left=start, height=0.7, color=colour, edgecolor=SURFACE, linewidth=1)
            if value >= 0:
                pos += value
            else:
                neg += value
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_yticks(range(len(d)), [f"{_surname(w)} v {_surname(l)}" for w, l in zip(d.match_winner, d.match_loser)],
                  fontsize=7)
    ax.set_xlabel("Match winner's point margin (rallies with a recorded winner or error)")
    _style(ax, "x")
    ax.legend(handles=margin_legend_handles(), loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8,
              ncol=2, handlelength=1)
    return _save(fig, out)


@_or_no_data
def plot_shot_mix(df: pd.DataFrame, out: Path) -> Path:
    """Q6: each player's share of each shot type, side by side."""
    players = list(dict.fromkeys(df.player))
    shots = [s for s in MERGED_CLASSES if s in set(df.shot)]
    x = np.arange(len(shots))
    width = 0.8 / max(len(players), 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (player, colour) in enumerate(zip(players, PLAYER_COLOURS)):
        part = df[df.player == player].set_index("shot").reindex(shots)
        offset = (i - (len(players) - 1) / 2) * width
        ax.bar(x + offset, part.share, width=width * 0.9, color=colour, label=f"{player} ({int(part.strokes.max()):,} shots)",
               yerr=[part.share - part.low, part.high - part.share], ecolor=TEXT_2, error_kw={"elinewidth": 1})
    ax.set_xticks(x, [SHOT_NAMES[s] for s in shots])
    percent_axis(ax.yaxis, 0.05)
    ax.set_ylabel("Share of the player's shots after the serve")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return _save(fig, out)


def draw_half_court(ax, near: bool = False) -> None:
    """One half of the court as the video shows it. Far half: back boundary at the top, the net at the bottom.

    With `near`, the near half instead: the net at the top, the back boundary at the bottom.
    """
    def y(from_back: float) -> float:
        return COURT_LENGTH_M - from_back if near else from_back

    side = (COURT_WIDTH_M - SINGLES_WIDTH_M) / 2
    short_service = NET_Y_M - SHORT_SERVICE_FROM_NET_M
    line = {"color": TEXT_2, "linewidth": 1}
    ax.plot([0, COURT_WIDTH_M, COURT_WIDTH_M, 0, 0], [y(0), y(0), y(NET_Y_M), y(NET_Y_M), y(0)], **line)
    for x in (side, COURT_WIDTH_M - side):
        ax.plot([x, x], [y(0), y(NET_Y_M)], **line)
    for back in (DOUBLES_LONG_SERVICE_M, short_service):
        ax.plot([0, COURT_WIDTH_M], [y(back), y(back)], **line)
    ax.plot([COURT_WIDTH_M / 2, COURT_WIDTH_M / 2], [y(0), y(short_service)], **line)
    ax.plot([-0.2, COURT_WIDTH_M + 0.2], [y(NET_Y_M), y(NET_Y_M)], color=TEXT, linewidth=2.5)
    ax.annotate("net", (COURT_WIDTH_M / 2, y(NET_Y_M)), xytext=(0, 4 if near else -11), textcoords="offset points",
                ha="center", fontsize=8, color=TEXT_2)


@_or_no_data
def plot_landings(points: dict[str, pd.DataFrame], out: Path) -> Path:
    """Q6: where each player's shots land in the opponent's half, as a share of their landings per cell."""
    fig, axes = _panels(len(points), width=3.2, height=4.4, sharey=False)
    xs = np.arange(-0.5, COURT_WIDTH_M + 0.5 + 1e-9, LANDING_BIN_M)
    ys = np.arange(-1.5, NET_Y_M + 1e-9, LANDING_BIN_M)
    image = None
    for ax, (player, pts) in zip(axes, points.items()):
        if len(pts):
            counts, _, _ = np.histogram2d(pts.x, pts.y, bins=[xs, ys])
            share = counts.T / len(pts)
            image = ax.pcolormesh(xs, ys, share, cmap=DENSITY, vmin=0, vmax=max(float(share.max()), 1e-9))
        else:
            ax.text(COURT_WIDTH_M / 2, NET_Y_M / 2, "no data", ha="center", va="center", color=TEXT_2)
        draw_half_court(ax)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(NET_Y_M + 0.4, ys[0])  # far back boundary at the top, the net at the bottom
        ax.set_aspect("equal")
        ax.set_title(f"{player}\n({len(pts):,} landings)", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    if image is not None:
        bar = fig.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
        bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        bar.set_label(f"Share of landings per {LANDING_BIN_M:g} m cell", color=TEXT)
        bar.outline.set_visible(False)
    return _save(fig, out)
