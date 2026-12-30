"""The full-match page, its data files and its numbers."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD, FOLDER = ROOT / "dashboard", ROOT / "dashboard" / "static" / "matches"
sys.path.insert(0, str(DASHBOARD))
import match_charts as charts  # noqa: E402

IDS = [m["id"] for m in json.loads((FOLDER / "matches.json").read_text(encoding="utf-8"))]


def rally(**changes):
    r = {"game": 1, "near": "a", "metres": [10.0, 20.0], "seen": [1.0, 1.0], "seconds": 1.0,
         "shots": [{"at": 0, "by": 0, "name": "serve"}, {"at": 1, "by": 1, "name": "smash"}, {"at": 2, "by": 0, "name": "net"}, {"at": 3, "by": 0, "name": "lob"}],
         "paths": [[[100, 1240]], [[100, 100], None]]}
    return {**r, **changes}


def test_both_players_are_seen_from_behind_whichever_end_they_play():
    near, far = charts.standing([rally()], 0), charts.standing([rally(near="b", paths=[[[510, 100]], [None]])], 0)
    assert near.round(6).values.tolist() == far.round(6).values.tolist() == [[1.0, 1.0]]  # a metre from the left and from the back line
    assert len(charts.standing([rally()], 1)) == 1  # not where they weren't seen


def test_shot_shares_leave_the_serve_out():
    df = charts.shot_shares([rally()], ("A", "B")).set_index(["who", "what"]).share
    assert df["A"].sum() == df["B"].sum() == 1 and df["A", "net"] == 0.5 and df["B", "smash"] == 1


def test_the_page_names_the_share_furthest_from_the_hand_labels():
    m = {"rallies": [rally()], "check": {"by_hand": [{"serve": 9, "net": 1, "lob": 3}, {"smash": 5}]}}
    off = charts.furthest_off(m, ("A", "B"))
    assert (off.who, off.share, off.by_hand) in (("A", 0.5, 0.25), ("A", 0.5, 0.75))


def test_the_games_add_up_to_the_match():
    table = charts.game_table({"games": ["21-10", "21-5*"], "rallies": [rally(), rally(), rally(game=2)]}, ("A", "B"))
    assert table["A ran"].tolist() == ["20 m", "10 m", "30 m"] and table.Rallies.tolist() == ["2", "1", "3"]
    assert table.Score.tolist() == ["21-10", "21-5", ""]


@pytest.mark.parametrize("match_id", IDS)
def test_every_match_file_is_consistent(match_id):
    m = charts.load(FOLDER / f"{match_id}.json")
    before, starts = {}, [r["from"] for r in m["rallies"]]
    assert re.fullmatch(r"[\w-]{11}", m["video"]) and starts == sorted(starts) and starts[0] > 0  # seconds of the YouTube video
    for r in m["rallies"]:
        a, b = before.get(r["game"], (0, 0))
        gained = (r["score"][0] - a, r["score"][1] - b)
        assert min(gained) >= 0 and gained["ab".index(r["won"])] >= 1, (r["game"], r["rally"])  # the winner of the rally got the point
        before[r["game"]] = r["score"]
        steps = round(r["seconds"] / m["step"]) + 1
        assert all(abs(len(p) - steps) <= 1 for p in r["paths"]) and all(0 <= s["at"] <= r["seconds"] + 0.1 for s in r["shots"])
        assert all(0 <= x < 9 * r["seconds"] + 5 for x in r["metres"])
    assert len(before) == len(m["games"])
    check = m["check"]
    assert 0.95 < check["found"] / check["labelled_strokes"] <= 1 and 0.8 < check["named_right"] / check["found"] <= 1


def test_every_match_opens_and_every_game_can_be_picked():
    at = AppTest.from_file(str(DASHBOARD / "matches_page.py"), default_timeout=60).run()
    titles = at.selectbox(key="full_match").options
    assert len(titles) == len(IDS) == 12
    for title in titles:
        at.selectbox(key="full_match").select(title).run()
        assert not at.exception, title
    at.segmented_control(key="part").set_value("Game 2").run()
    assert not at.exception and not at.get("file_uploader")


def test_every_match_file_is_in_the_repo():
    listed = subprocess.run(["git", "ls-files", "dashboard/static/matches"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert {Path(f).name for f in listed} == {"matches.json", *(f"{i}.json" for i in IDS)}
    assert sum(f.stat().st_size for f in FOLDER.iterdir()) < 5e6
