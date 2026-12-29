"""What Streamlit's servers install for the match explorer."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_explorer_installs_the_versions_it_was_tested_with():
    lock = dict(re.findall(r'^name = "([^"]+)"\nversion = "([^"]+)"', (ROOT / "uv.lock").read_text(encoding="utf-8"), re.M))
    lines = [ln for ln in (ROOT / "dashboard" / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"]
    pins = dict(ln.split("==") for ln in lines)
    assert {"streamlit", "altair", "pandas", "numpy", "pyarrow"} <= set(pins)
    assert not {"torch", "gradio", "opencv-python"} & set(pins)  # too big, or needs a screen
    for name, version in pins.items():
        assert version == lock[name.removesuffix("-headless")], name


def test_every_file_the_rally_page_plays_is_in_the_repo():
    # The host gets a copy of the repo: a video that is only on this computer would leave the page empty there.
    import json
    import subprocess
    root = Path(__file__).parents[1]
    folder = "dashboard/static/rallies"
    saved = set(subprocess.run(["git", "ls-files", folder], cwd=root, check=True, capture_output=True, text=True).stdout.split())
    listed = json.loads((root / folder / "rallies.json").read_text(encoding="utf-8"))
    assert listed and {f"{folder}/{r['id']}{kind}" for r in listed for kind in (".mp4", ".jpg", ".json")} <= saved
