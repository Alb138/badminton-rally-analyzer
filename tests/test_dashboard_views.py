import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
import views  # noqa: E402

from badminton_analyzer.analytics.players import landings, profile_gaps, shot_mix  # noqa: E402
from tests.analytics_data import rally_rows  # noqa: E402

AXELSEN, CHOU = "Viktor AXELSEN", "CHOU Tien Chen"


@pytest.fixture(scope="module")
def data():
    return views.load(ROOT / "dashboard" / "data")


def test_the_published_tables_give_the_analysis_pages_numbers(data):
    # docs/results/shuttleset_analysis.md: the data table and question 6
    assert (len(data.matches), len(data.rallies), len(data.strokes)) == (44, 3683, 36483)
    mix = shot_mix(data.strokes, (AXELSEN, CHOU)).set_index(["player", "shot"]).share
    assert (round(mix[AXELSEN, "lob"], 3), round(mix[CHOU, "lob"], 3)) == (0.270, 0.143)
    lob = profile_gaps("shot", data.strokes, (AXELSEN, CHOU)).set_index("shot").loc["lob"]
    assert [round(100 * v, 1) for v in lob] == [12.7, 8.4, 16.9]


def test_every_match_has_a_readable_title_and_its_winner_won(data):
    for m in data.matches.itertuples():
        sets = [tuple(map(int, s.strip("*").split("-"))) for s in m.score.split(", ")]
        assert sum(a > b for a, b in sets) == 2 and sum(a < b for a, b in sets) <= 1, m.match_id
        title = views.match_title(m)
        assert views.name(m.winner) in title and views.name(m.loser) in title and m.date[:4] in title
    assert data.matches.score.str.contains(r"\*").sum() == 3  # labels that stop before the set is over


def test_names_are_written_the_usual_way():
    assert [views.name(p) for p in (AXELSEN, CHOU, "PUSARLA V. Sindhu", "An Se Young")] == [
        "Viktor Axelsen", "Chou Tien Chen", "Pusarla V. Sindhu", "An Se Young"]


def test_players_are_listed_by_how_many_matches_they_have(data):
    men = views.players(data.matches, "MS")
    assert men[AXELSEN] == men[CHOU] == 11 and list(men.values()) == sorted(men.values(), reverse=True)
    assert "Carolina MARIN" not in men and "Carolina MARIN" in views.players(data.matches, "WS")


GAPS = pd.DataFrame([{"shot": "smash", "diff": 0.05, "low": 0.02, "high": 0.08}, {"shot": "lob", "diff": -0.05, "low": -0.09, "high": -0.01},
                     {"shot": "net", "diff": 0.05, "low": -0.02, "high": 0.12}, {"shot": "drop", "diff": np.nan, "low": np.nan, "high": np.nan}])


def test_a_difference_is_clear_only_when_its_interval_excludes_zero():
    v = views.verdicts(GAPS, "shot", ("Ann", "Bea"), (5, 9)).set_index("What")["Verdict"]
    assert v["smash"] == "Ann more" and v["lob"] == "Bea more"
    assert v["net"] == "No clear difference" and v["drop"] == "No data"


def test_no_difference_is_clear_with_too_few_matches():
    v = views.verdicts(GAPS, "shot", ("Ann", "Bea"), (4, 9))
    assert set(v["Verdict"]) == {"Too few matches", "No data"}
    assert (v["95% interval"] == "–").all()  # an interval from 4 matches would look more certain than it is


def test_the_landing_map_shares_add_up_and_keep_landings_that_are_out(data):
    pts = landings(data.strokes, AXELSEN)
    cells = views.landing_cells(pts)
    assert cells.share.sum() == pytest.approx(1, abs=0.01)
    assert (cells.y < 0).any()  # past the back line
    assert views.landing_cells(pts.iloc[:0]).empty


def test_the_winners_and_errors_of_one_match():
    r = rally_rows(ending=["winner", "out", "net", "unknown"], ender=["P1", "P2", "P1", "P1"], winner=["P1", "P1", "P2", "P1"])
    t = views.winners_and_errors(r, "P1", "P2").set_index(["player", "what"])["count"]
    assert t["P1", "winner"] == 1 and t["P1", "into the net"] == 1 and t["P2", "out"] == 1 and t["P2", "winner"] == 0


def test_the_score_starts_at_zero_and_ends_at_the_final_score(data):
    m = data.matches.iloc[0]
    s = views.score_lines(data.rallies[data.rallies.match_id == m.match_id], m.winner, m.loser)
    ends = s.groupby(["set", "player"], sort=False).score.agg(["first", "last"])
    assert (ends["first"] == 0).all()
    assert [f"{a}-{b}" for a, b in ends["last"].to_numpy().reshape(-1, 2)] == m.score.split(", ")


def test_charts_are_valid_even_without_data(data):
    pts = landings(data.strokes, AXELSEN)
    mix = shot_mix(data.strokes, (AXELSEN,))
    m = data.matches.iloc[0]
    one = data.rallies[data.rallies.match_id == m.match_id]
    who = (m.loser, m.winner)
    for chart in (views.landing_map(pts), views.landing_map(pts.iloc[:0]), views.share_bars(mix, "shot"), views.share_bars(mix.iloc[:0], "shot"),
                  *views.score_charts(one, m.winner, m.loser, who).values(), views.tally_chart(one, *who)):
        assert chart.to_dict()["$schema"]


def test_the_chosen_player_keeps_the_first_colour_when_they_lost(data):
    m = data.matches.iloc[0]
    charts = views.score_charts(data.rallies[data.rallies.match_id == m.match_id], m.winner, m.loser, (m.loser, m.winner))
    assert list(charts) == ["Set 1", "Set 2", "Set 3"]
    scale = charts["Set 1"].to_dict()["encoding"]["color"]["scale"]
    assert scale["domain"] == [views.name(m.loser), views.name(m.winner)] and scale["range"] == list(views.PLAYER_COLOURS)


def test_the_landing_map_fits_a_small_phone(data):
    assert views.landing_map(landings(data.strokes, AXELSEN)).to_dict()["width"] + 10 <= 360 - 32  # padding, page margins


def test_differences_say_once_that_they_are_in_points():
    assert views.verdicts(GAPS, "shot", ("Ann", "Bea"), (5, 9))["Points"].tolist() == ["+5.0", "-5.0", "+5.0", "–"]


def test_the_main_findings_only_use_numbers_from_the_published_analysis():
    page = (ROOT / "docs" / "results" / "shuttleset_analysis.md").read_text(encoding="utf-8")
    for title, picture, words in views.FINDINGS:
        numbers = re.findall(r"\d+\.\d+%?|\d+ of \d+", words)
        assert numbers and all(n in page for n in numbers), title
        assert (ROOT / "docs" / "results" / "shuttleset_analysis" / picture).is_file()


def test_the_introduction_counts_what_is_in_the_data(data):
    n_players = len({*data.matches.winner, *data.matches.loser})
    assert f"{n_players} professional" in views.INTRO and f"{len(data.strokes):,} shots" in views.INTRO
    assert f"{len(data.matches)} matches" in views.INTRO


def test_the_verdict_comes_first_so_a_phone_shows_it():
    assert list(views.verdicts(GAPS, "shot", ("Ann", "Bea"), (5, 9)))[:2] == ["What", "Verdict"]


def test_the_legend_is_page_text_that_can_wrap(data):
    html = views.legend(("Ann <b>", "Bea"))
    assert "Ann &lt;b&gt;" in html and "Bea" in html and all(c in html for c in views.PLAYER_COLOURS)
    mix = shot_mix(data.strokes, (AXELSEN, CHOU))
    assert views.share_bars(mix, "shot").to_dict()["layer"][0]["encoding"]["color"]["legend"] is None


def test_swapping_the_players_only_flips_the_signs(data):
    one = views.gaps("shot", data, (AXELSEN, CHOU)).set_index("shot")
    other = views.gaps("shot", data, (CHOU, AXELSEN)).set_index("shot")
    assert [round(100 * v, 1) for v in one.loc["lob"]] == [12.7, 8.4, 16.9]  # as on the analysis page
    assert np.allclose(one[["diff", "low", "high"]], -other[["diff", "high", "low"]])


def test_points_without_a_label_are_counted(data):
    missing = {m: views.missing_points(part) for m, part in data.rallies.groupby("match_id")}
    assert sum(missing.values()) == 41 and sum(n > 0 for n in missing.values()) == 12
    r = pd.DataFrame({"set_id": [1, 1, 2], "rally": [1, 3, 1], "score_a": [1, 2, 0], "score_b": [0, 1, 1]})
    assert views.missing_points(r) == 1  # 1-0, then 2-1
