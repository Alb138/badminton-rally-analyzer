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
