"""The match explorer opened by Streamlit's own test runner, without a browser."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


@pytest.fixture
def page():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def text(at) -> str:
    return " ".join(str(e.value) for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning")
                    for e in at.get(kind))


def test_the_page_opens_with_a_player_and_says_where_the_data_is_from(page):
    assert [t.label for t in page.tabs] == ["Player", "Compare two players", "One match", "Main findings", "Analyze a video"]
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


def test_the_video_page_loads_when_its_tab_is_opened_and_then_stays(page):
    def frames():
        return [f.proto.src for f in page.get("iframe")]
    assert frames() == []  # nobody waits for it, or wakes it, just by opening the explorer
    page.session_state["tab"] = "Analyze a video"
    page.run()
    assert not page.exception and frames() == ["https://alb138-badminton-rally-analyzer.hf.space"]
    page.session_state["tab"] = "Player"
    page.run()
    assert len(frames()) == 1  # a result isn't lost by looking at another tab
