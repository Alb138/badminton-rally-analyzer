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


def prepare(tmp_path, *extra):
    subprocess.run([sys.executable, "scripts/kaggle_prepare.py", "--username", "someone", "--out", str(tmp_path), *extra],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    return json.loads((tmp_path / "strokes" / "kernel-metadata.json").read_text(encoding="utf-8"))


def test_strokes_kernel_reads_the_rally_clip_dataset(tmp_path):
    # YouTube blocks Kaggle, so the rally clips are uploaded as a private dataset and read from there.
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    meta = prepare(tmp_path)
    assert meta["id"] == "someone/badminton-shuttleset-strokes" and meta["enable_gpu"] is True
    assert meta["dataset_sources"] == ["someone/badminton-shuttleset-rallies"] and meta["kernel_sources"] == []
    code = (tmp_path / "strokes" / "strokes_kernel.py").read_text(encoding="utf-8")
    assert f'REF = "{head}"' in code and "source_commit.txt" in code and "resolve_clip_paths" in code
    assert not (tmp_path / "videos").exists()  # the YouTube-on-Kaggle download run is retired


def test_smoke_strokes_kernel_is_cheap(tmp_path):
    meta = prepare(tmp_path, "--smoke")
    assert meta["id"] == "someone/badminton-shuttleset-strokes-smoke"
    assert meta["dataset_sources"] == ["someone/badminton-shuttleset-rallies"]
    assert "SMOKE = True" in (tmp_path / "strokes" / "strokes_kernel.py").read_text(encoding="utf-8")


def test_rallies_dataset_wraps_the_clips_in_one_folder(tmp_path):
    # Kaggle unpacks each uploaded folder without its own level; the match folders must sit one level down,
    # inside a single wrapping folder, or every match's clips would land in one place.
    upload = tmp_path / "rally_upload"
    (upload / "rally_clips" / "M").mkdir(parents=True)
    (upload / "rally_clips" / "rally_manifest.csv").write_text("match_id\n", encoding="utf-8")
    (upload / "rally_clips" / "M" / "00010.000.mp4").write_bytes(b"x" * 1000)
    run = subprocess.run([sys.executable, "scripts/kaggle_prepare.py", "--username", "someone", "--out",
                          str(tmp_path / "push"), "--kernels", "strokes", "--rallies-dataset",
                          "--rallies-upload", str(upload)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    meta = json.loads((upload / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/badminton-shuttleset-rallies"
    assert sorted(p.name for p in upload.iterdir()) == ["dataset-metadata.json", "rally_clips"]


def test_rallies_dataset_refuses_an_unwrapped_layout(tmp_path):
    upload = tmp_path / "rally_upload"
    (upload / "M").mkdir(parents=True)
    (upload / "rally_manifest.csv").write_text("match_id\n", encoding="utf-8")
    run = subprocess.run([sys.executable, "scripts/kaggle_prepare.py", "--username", "someone", "--out",
                          str(tmp_path / "push"), "--kernels", "strokes", "--rallies-dataset",
                          "--rallies-upload", str(upload)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode != 0 and "rally_clips" in run.stderr
    assert not (upload / "dataset-metadata.json").exists()


def test_shot_training_kernels_read_the_strokes_run(tmp_path):
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    prepare(tmp_path)
    for name, code_file in (("shot_pose", "shot_pose_kernel.py"), ("shot_video", "shot_video_kernel.py")):
        meta = json.loads((tmp_path / name / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == f"someone/badminton-{name.replace('_', '-')}-train" and meta["enable_gpu"] is True
        assert meta["kernel_sources"] == ["someone/badminton-shuttleset-strokes"] and meta["dataset_sources"] == []
        code = (tmp_path / name / code_file).read_text(encoding="utf-8")
        assert f'REF = "{head}"' in code and "source_commit.txt" in code and "train_shots.py" in code
        assert "--exclude /kaggle/working/repo/configs/shuttleset_excluded.yaml" in code
    smoke = tmp_path / "smoke"
    prepare(smoke, "--smoke")
    meta = json.loads((smoke / "shot_video" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["kernel_sources"] == ["someone/badminton-shuttleset-strokes-smoke"]


def test_smoke_strokes_covers_one_match_per_split_and_quotes_names():
    # The training smoke runs need a val and a test match too; ShuttleSet names contain spaces.
    code = (ROOT / "kaggle" / "strokes" / "strokes_kernel.py").read_text(encoding="utf-8")
    assert '("train", "val", "test")' in code and "shlex.quote" in code


def test_hits_kernel_reads_rallies_and_the_trained_tracknet_even_in_smoke(tmp_path):
    # The TrackNet weights come from the Phase 2 training run's output (no upload); the smoke run must use
    # those same weights, not a 1-epoch smoke model.
    for extra, slug in (((), "badminton-hit-eval"), (("--smoke",), "badminton-hit-eval-smoke")):
        out = tmp_path / slug
        prepare(out, *extra)
        meta = json.loads((out / "hits" / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == f"someone/{slug}" and meta["enable_gpu"] is True
        assert meta["dataset_sources"] == ["someone/badminton-shuttleset-rallies"]
        assert meta["kernel_sources"] == ["someone/badminton-tracknet-train"]
    code = (tmp_path / "badminton-hit-eval" / "hits" / "hits_kernel.py").read_text(encoding="utf-8")
    assert "fe5de428c59a2394" in code and "eval_hits.py" in code and "source_commit.txt" in code


def test_training_matches_run_is_its_own_kernel_from_the_same_script(tmp_path):
    prepare(tmp_path)
    meta = json.loads((tmp_path / "hits_train" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/badminton-hit-train-tables" and meta["is_private"] is True
    code, usual = ((tmp_path / d / "hits_kernel.py").read_text(encoding="utf-8") for d in ("hits_train", "hits"))
    assert "\nTRAIN = True" in code and "\nTRAIN = False" in usual
    # Matches whose labels don't line up with their video would teach the wrong moments.
    assert "--share 1/2" in code and "--share 2/2" in code and "--exclude configs/shuttleset_excluded.yaml" in code
