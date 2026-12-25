import subprocess
import sys
from itertools import cycle
from pathlib import Path

import pandas as pd

from badminton_analyzer.tracking.report import END, START
from tests.analytics_data import homography_frame, matches_frame, raw_rally

ROOT = Path(__file__).parents[1]
CHARTS = ["endings.png", "risk_reward.png", "serve.png", "margin.png", "shot_mix.png", "landings.png"]
MATCHES = [("M1", "Viktor AXELSEN", "Kento MOMOTA"), ("M2", "CHOU Tien Chen", "Kento MOMOTA"),
           ("W1", "An Se Young", "Carolina MARIN"), ("W2", "Carolina MARIN", "An Se Young")]
# (hitters, end reason): a mix of lengths and endings; the score follows from who won each rally.
RALLIES = [("AB", "出界"), ("ABA", "對手落地致勝"), ("ABAB", "掛網"), ("A", "未過網"), ("ABABABAB", "對手落地致勝"),
           ("ABABABABABABAB", "出界"), ("AB", "對手落地致勝"), ("ABABA", "掛網"), ("ABABABABA", "對手落地致勝"),
           ("ABA", "出界"), ("ABABABABABABABA", "對手落地致勝"), ("AB", None)]
SHOTS = cycle(["殺球", "長球", "放小球", "挑球", "切球", "推球", "平球"])


def write_shuttleset(root: Path) -> None:
    for match, _, _ in MATCHES:
        rows, a, b = [], 0, 0
        for i, (hitters, reason) in enumerate(RALLIES, 1):
            last = hitters[-1]
            side = last if reason in (None, "對手落地致勝") else ("B" if last == "A" else "A")
            a, b = a + (side == "A"), b + (side == "B")
            types = ["發短球"] + [next(SHOTS) for _ in hitters[1:]]
            rows += raw_rally(match, "set1", i, hitters, (a, b), reason, side, types=types)
        (root / match).mkdir(parents=True)
        pd.DataFrame(rows).drop(columns=["match_id", "set_id"]).to_csv(root / match / "set1.csv", index=False)
    matches_frame(MATCHES).to_csv(root / "match.csv", index=False)
    homography_frame([m for m, _, _ in MATCHES]).to_csv(root / "homography.csv", index=False)


def run_script(tmp_path: Path) -> Path:
    data = tmp_path / "data.yaml"
    if not data.exists():
        write_shuttleset(tmp_path / "set")
        data.write_text(f"shuttleset:\n  root: {(tmp_path / 'set').as_posix()}\n"
                        f"  match_csv: {(tmp_path / 'set' / 'match.csv').as_posix()}\n"
                        f"  class_map: {(ROOT / 'configs' / 'shot_classes.yaml').as_posix()}\n", encoding="utf-8")
    page = tmp_path / "page" / "analysis.md"
    subprocess.run([sys.executable, "scripts/shuttleset_analysis.py", "--data", str(data), "--out", str(page),
                    "--charts", str(tmp_path / "page" / "charts")], cwd=ROOT, check=True)
    return page


def test_script_writes_the_page_and_charts(tmp_path):
    page = run_script(tmp_path)
    text = page.read_text(encoding="utf-8")
    assert START in text and END in text
    assert "### Data" in text
    assert "fa30834" in text
    for name in CHARTS:
        assert (tmp_path / "page" / "charts" / name).stat().st_size > 1000
        assert f"](charts/{name})" in text


def test_rerunning_keeps_the_written_conclusions(tmp_path):
    page = run_script(tmp_path)
    page.write_text(page.read_text(encoding="utf-8") + "\n## What it shows\n\nA conclusion written by hand.\n",
                    encoding="utf-8")
    text = run_script(tmp_path).read_text(encoding="utf-8")
    assert text.count("A conclusion written by hand.") == 1
    assert text.count(START) == 1


def test_page_carries_every_number_the_conclusions_quote(tmp_path):
    text = run_script(tmp_path).read_text(encoding="utf-8")
    assert "hold only the serve" in text  # rallies whose labels stop at the serve
    assert "MS won minus lost" in text and "WS won minus lost" in text
    assert "odd number of strokes" in text  # why the server's win rate depends on rally length
    assert "Matches with a late and close rally" in text
    for phrase in ("Share of all these rallies ending in an error", "the loser hit more winners",
                   "the winner made more errors", "final set scores"):
        assert phrase in text, phrase
    assert "Axelsen minus Chou" in text
    assert "last 1.5 m" in text and "| serve |" not in text.split("### 6.")[1]
