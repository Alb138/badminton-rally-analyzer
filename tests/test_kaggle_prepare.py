import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_kernels_are_pinned_to_the_current_commit(tmp_path):
    # A Kaggle run must train exactly the code that's committed now, and record it,
    # not whatever a branch points to when Kaggle gets round to running it.
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run([sys.executable, "scripts/kaggle_prepare.py", "--username", "someone", "--out", str(tmp_path)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    for name, code_file in (("tracknet", "tracknet_kernel.py"), ("yolo", "yolo_kernel.py")):
        code = (tmp_path / name / code_file).read_text(encoding="utf-8")
        assert f'REF = "{head}"' in code
        assert "source_commit.txt" in code
        meta = json.loads((tmp_path / name / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True and meta["id"] == f"someone/badminton-{name}-train"
    yolo = (tmp_path / "yolo" / "yolo_kernel.py").read_text(encoding="utf-8")
    assert "ultralytics==8.4.213" in yolo
