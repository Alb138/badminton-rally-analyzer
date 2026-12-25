import imageio.v3 as iio
import numpy as np
import pandas as pd
import pytest

from badminton_analyzer.analytics import charts
from badminton_analyzer.analytics.tables import ENDINGS
from badminton_analyzer.data.shuttleset import MERGED_CLASSES

EVENTS = ["MS", "WS"]


def endings():
    return pd.DataFrame([{"event": e, "ending": k, "share": s, "low": s - 0.02, "high": s + 0.02, "rallies": 100}
                         for e in EVENTS for k, s in zip(ENDINGS, [0.34, 0.3, 0.24, 0.1, 0.02])])


def risk_reward():
    return pd.DataFrame([{"event": e, "shot": s, "strokes": 50, "win": 0.01 * i, "win_low": 0.0, "win_high": 0.02 * i,
                          "err": 0.05, "err_low": 0.04, "err_high": 0.06}
                         for e in EVENTS for i, s in enumerate(MERGED_CLASSES)])


def serve():
    return pd.DataFrame([{"event": e, "length": k, "server_win": 0.5, "low": 0.45, "high": 0.55, "rallies": 40}
                         for e in EVENTS for k in ["all", "1-3", "4-6", "7-12", "13+"]])


def margin():
    return pd.DataFrame({"match_id": ["M1", "M2", "M3"], "match_winner": ["Viktor AXELSEN", "Kento MOMOTA", "CHEN Long"],
                         "match_loser": ["CHOU Tien Chen", "NG Ka Long Angus", "LEE Zii Jia"],
                         "from_winners": [3, -2, 0], "from_errors": [5, 9, 4], "margin": [8, 7, 4]})


def shot_mix():
    return pd.DataFrame([{"player": p, "shot": s, "share": 1 / 8, "low": 0.1, "high": 0.15, "strokes": 400}
                         for p in ["Viktor AXELSEN", "CHOU Tien Chen"] for s in MERGED_CLASSES])


def landing_points():
    rng = np.random.default_rng(0)
    return {"Viktor AXELSEN": pd.DataFrame({"x": rng.uniform(0.5, 5.6, 300), "y": rng.uniform(0, 6.7, 300)}),
            "CHOU Tien Chen": pd.DataFrame({"x": rng.uniform(0.5, 5.6, 300), "y": rng.uniform(0, 6.7, 300)})}


CASES = {
    "endings": (charts.plot_endings, endings),
    "risk_reward": (charts.plot_risk_reward, risk_reward),
    "serve": (charts.plot_serve_advantage, serve),
    "margin": (charts.plot_margin, margin),
    "shot_mix": (charts.plot_shot_mix, shot_mix),
    "landings": (charts.plot_landings, landing_points),
}


@pytest.mark.parametrize("name", list(CASES))
def test_each_chart_writes_a_png(tmp_path, name):
    plot, data = CASES[name]
    out = plot(data(), tmp_path / "sub" / f"{name}.png")
    assert out == tmp_path / "sub" / f"{name}.png"
    img = iio.imread(out)
    assert img.shape[0] > 100 and img.shape[1] > 100


def test_landing_map_with_no_points_still_writes_a_png(tmp_path):
    out = charts.plot_landings({"Viktor AXELSEN": pd.DataFrame({"x": [], "y": []})}, tmp_path / "empty.png")
    assert iio.imread(out).shape[0] > 100


def test_margin_legend_colours_match_the_bars():
    from matplotlib.colors import to_hex
    handles = charts.margin_legend_handles()
    assert [to_hex(h.get_facecolor()) for h in handles] == [charts.ERROR_COLOUR, charts.WINNER_COLOUR]


def test_point_labels_do_not_overlap():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3))
    xs, ys = [0.050, 0.052, 0.054, 0.055], [0.010, 0.011, 0.012, 0.010]
    ax.scatter(xs, ys)
    ax.set_xlim(0, 0.16)
    ax.set_ylim(0, 0.16)
    texts = charts.label_points(ax, xs, ys, ["drop", "clear", "lob", "net"])
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in texts]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    plt.close(fig)


def test_percent_axis_labels_equal_their_tick_positions():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.set_xlim(0, 0.17)
    charts.percent_axis(ax.xaxis, 0.05)
    fig.canvas.draw()
    labels = {round(float(p), 4): t.get_text() for p, t in zip(ax.get_xticks(), ax.get_xticklabels()) if t.get_text()}
    assert all(float(text.rstrip("%").replace("\u2212", "-")) / 100 == pytest.approx(pos) for pos, text in labels.items())
    assert labels[0.05] == "5%"
    plt.close(fig)


@pytest.mark.parametrize("name", list(CASES))
def test_a_chart_with_no_rows_writes_a_no_data_panel(tmp_path, name):
    out = CASES[name][0]({} if name == "landings" else pd.DataFrame(), tmp_path / f"{name}.png")
    assert iio.imread(out).shape[0] > 100
