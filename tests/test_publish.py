import json
import re

import pytest

from scripts.publish import WEIGHTS, assemble, model_card, requirements

USER = "some-user"


@pytest.fixture
def examples(tmp_path):
    folder = tmp_path / "examples"
    (folder / "one").mkdir(parents=True)
    for name in ("annotated.mp4", "report.png", "stats.json"):
        (folder / "one" / name).write_text("{}")
    (folder / "examples.json").write_text(json.dumps([{"id": "one", "title": "One"}]))
    return folder


def test_the_space_folder_has_everything_the_app_needs(tmp_path, examples):
    out = assemble(USER, tmp_path / "space", examples)
    for name in ("app.py", "shared_gpu.py", "README.md", "requirements.txt", "LICENSE", "configs/pipeline.yaml", "examples/examples.json",
                 "examples/one/annotated.mp4", "badminton_analyzer/app.py", "badminton_analyzer/pipeline.py",
                 "badminton_analyzer/hitmodel/hit_model.pt", "badminton_analyzer/shotmodels/shot_model.pt"):  # small: they come with the code
        assert (out / name).is_file(), name


def test_the_space_folder_has_no_weights_caches_or_leftovers(tmp_path, examples):
    (assemble(USER, tmp_path / "space", examples) / "examples" / "old").mkdir()  # left from an earlier assembly
    out = assemble(USER, tmp_path / "space", examples)
    names = [p.as_posix() for p in out.rglob("*")]
    assert not [n for n in names if n.endswith((".pyc", "__pycache__", "examples/old"))]
    assert sorted(n.rsplit("/", 1)[1] for n in names if n.endswith(".pt")) == ["hit_model.pt", "shot_model.pt"]


def test_only_a_folder_it_made_is_ever_replaced(tmp_path, examples):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "thesis.txt").write_text("important")
    with pytest.raises(SystemExit, match="not a folder made by"):
        assemble(USER, tmp_path / "mine", examples)
    assert (tmp_path / "mine" / "thesis.txt").exists()


def test_requirements_are_the_projects_at_the_versions_it_was_tested_with():
    lines = requirements().splitlines()
    names = [re.split(r"[=<>\[ ]", line)[0] for line in lines]
    assert all(re.fullmatch(r"[a-z0-9-]+==[0-9.]+", line) for line in lines), lines  # and no "+cu128" builds
    assert "torch==2.11.0" in lines  # supported by ZeroGPU
    assert {"torchvision", "ultralytics", "numpy", "opencv-python"} <= set(names)
    assert "yt-dlp" not in names  # only for downloading training videos
    assert "gradio" not in names  # the Space's own setting picks its version
    assert "spaces" not in names  # Hugging Face installs its own version; asking for another stops the build


def test_the_page_header_is_what_hugging_face_expects(tmp_path, examples):
    text = (assemble(USER, tmp_path / "space", examples) / "README.md").read_text(encoding="utf-8")
    header = text.split("---")[1]
    for line in ("sdk: gradio", "app_file: app.py", "license: agpl-3.0", 'python_version: "3.12.12"'):
        assert line in header
    assert f"{USER}/badminton-rally-analyzer" in header  # where the weights come from


def test_the_model_card_names_both_models_and_their_limits():
    card = model_card()
    assert all(name in card for name in WEIGHTS)
    assert "license: agpl-3.0" in card and "ShuttleSet" in card and "NYCU" in card
