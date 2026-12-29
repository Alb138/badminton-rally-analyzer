import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]


def run_dir(path, labels, preds, val_f1):
    path.mkdir(parents=True)
    probs = np.eye(8)[preds]
    df = pd.DataFrame({"stroke_id": [f"M|set1|1|{i}" for i in range(len(labels))], "match_id": "M", "label": labels,
                       "pred": preds, **{f"p_{k}": probs[:, k] for k in range(8)}})
    df.to_csv(path / "predictions_test.csv", index=False)
    df.to_csv(path / "predictions_val.csv", index=False)
    pd.DataFrame({"epoch": [1, 2], "train_loss": [2.0, 1.0], "val_macro_f1": [0.3, val_f1], "val_accuracy": [0.4, 0.5],
                  "seconds": [10.0, 10.0]}).to_csv(path / "metrics.csv", index=False)
    (path / "config.json").write_text(json.dumps({"model": path.name, "epochs": 2}), encoding="utf-8")
    (path / "best.pt").write_bytes(b"weights")
    (path.parent / "source_commit.txt").write_text("abc1234def\n", encoding="utf-8")


def test_models_are_compared_on_the_strokes_they_all_have(tmp_path):
    run_dir(tmp_path / "a" / "run", [1, 1, 2, 3], [1, 1, 2, 3], 0.6)
    run_dir(tmp_path / "b" / "run", [1, 1, 2], [1, 1, 1], 0.5)  # one stroke short
    out = tmp_path / "shots.md"
    subprocess.run([sys.executable, "scripts/eval_shots.py", "--runs", f"a={tmp_path / 'a' / 'run'}", f"b={tmp_path / 'b' / 'run'}",
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True, text=True)
    text = out.read_text(encoding="utf-8")
    assert "Test split: 3 strokes" in text and "1 more that not every model could be scored on" in text
    assert "| b | " in text and "| 0.667 | 0.500 |" in text


def test_eval_shots_writes_tables_with_majority_baseline(tmp_path):
    labels = [1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 0, 2]
    run_dir(tmp_path / "pose" / "run", labels, labels, 0.61)  # perfect
    run_dir(tmp_path / "video" / "run", labels, [1] * 12, 0.42)  # always "net"
    out = tmp_path / "shots.md"
    subprocess.run([sys.executable, "scripts/eval_shots.py", "--runs", f"pose={tmp_path / 'pose' / 'run'}",
                    f"video={tmp_path / 'video' / 'run'}", "--out", str(out)], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    text = out.read_text(encoding="utf-8")
    assert "| pose | 1.000 | 1.000 | 0.610 |" in text  # test macro-F1, accuracy, best val macro-F1
    assert "| majority class (net) |" in text
    assert "Confusion matrix: video" in text and "push_rush" in text
    assert "abc1234" in text  # provenance: the commit the run trained
    assert "<!-- results:start -->" in text
