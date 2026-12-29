"""The public page opened by Streamlit's own test runner, without a browser."""
import json
import sys
import types
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from badminton_analyzer.video_io import count_frames

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"


@pytest.fixture(autouse=True)
def same_modules_afterwards():
    """app.py forgets the project's modules when files change; other tests keep the ones they imported."""
    def ours():
        return {n: m for n, m in sys.modules.items() if n.split(".")[0] in ("badminton_analyzer", "views", "match_charts")}
    before = ours()
    yield
    for n in ours():
        del sys.modules[n]
    sys.modules.update(before)


@pytest.fixture
def page():
    at = AppTest.from_file(str(DASHBOARD / "players_page.py"), default_timeout=60).run()
    assert not at.exception
    return at


def text(at) -> str:
    return " ".join(str(e.value) for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning")
                    for e in at.get(kind))


def test_the_page_opens_with_a_player_and_says_where_the_data_is_from(page):
    assert [t.label for t in page.tabs] == ["Player", "Compare two players", "One match", "Main findings"]
    said = text(page)
    assert "11 matches" in said and "ShuttleSet" in said and "unforced" in said


def test_it_opens_for_every_player(page):
    for event in ("Men's singles", "Women's singles"):
        page.radio(key="event").set_value(event).run()
        for player in page.selectbox(key="player").options:
            page.selectbox(key="player").select(player).run()
            assert not page.exception, player
    assert "1 match" in text(page)  # the last players listed have one


def test_two_players_who_have_met_can_be_compared(page):
    page.selectbox(key="player").select("Viktor Axelsen (11 matches)").run()
    page.selectbox(key="other").select("Ng Ka Long Angus (7 matches)").run()
    assert not page.exception
    verdicts = {v for table in page.dataframe for v in table.value.get("Verdict", [])}
    assert verdicts & {"Viktor Axelsen more", "Ng Ka Long Angus more"} and "Too few matches" not in verdicts


def test_with_too_few_matches_no_difference_is_called_clear(page):
    page.radio(key="event").set_value("Women's singles").run()
    assert not page.exception
    verdicts = {v for table in page.dataframe for v in table.value.get("Verdict", [])}
    assert verdicts <= {"Too few matches", "No data"} and "Too few matches" in verdicts


def test_every_match_of_a_player_opens(page):
    page.selectbox(key="player").select("Viktor Axelsen (11 matches)").run()
    matches = page.selectbox(key="match").options
    assert len(matches) == 11
    for match in matches:
        page.selectbox(key="match").select(match).run()
        assert not page.exception, match
    page.selectbox(key="match").select(next(m for m in matches if "Indonesia Masters 2020 semi-final" in m)).run()
    assert "last point" in text(page)  # its labels stop before the match is over


def test_the_site_opens_on_the_rally_video():
    at = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Badminton rally analyzer"
    assert [link.proto.page for link in at.get("page_link")] == ["matches", "players"]  # phones hide the menu at the top


def test_the_first_page_only_shows_results_and_asks_for_nothing():
    at = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60).run()
    assert not at.exception and not at.button and not at.get("iframe") and not at.get("file_uploader")
    assert "upload" not in text(at).lower()


def test_every_example_rally_is_complete():
    folder = DASHBOARD / "static" / "rallies"
    listed = json.loads((folder / "rallies.json").read_text(encoding="utf-8"))
    assert len(listed) == 3
    for r in listed:
        data = json.loads((folder / f"{r['id']}.json").read_text(encoding="utf-8"))
        for p in data["players"].values():
            assert {len(p[k]) for k in ("court", "joints", "head", "distance")} == {data["frames"]} == {len(data["shuttle"])}
        assert count_frames(folder / f"{r['id']}.mp4", 10**6) == data["frames"] and (folder / f"{r['id']}.jpg").is_file()


def test_an_updated_page_does_not_run_with_old_code_still_in_memory():
    # Streamlit's servers pull new files without restarting: a file imported before the update stays in memory.
    at = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60).run()
    old = types.ModuleType("views")
    old.__file__ = str(DASHBOARD / "views.py")
    sys.modules["views"] = old  # without any of today's functions
    at.switch_page("matches_page.py").run()
    assert at.exception  # nothing says the files have changed, so it is used as it is
    (DASHBOARD / "views.py").touch()  # what an update does
    at.run()
    assert not at.exception and at.title[0].value == "Full matches"
