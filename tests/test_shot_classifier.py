import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.shotmodels.classifier import (
    PoseShotClassifier,
    VideoShotClassifier,
    hitter_window,
    make_shot_classifier,
)
from badminton_analyzer.shotmodels.pose_model import PoseTransformer
from badminton_analyzer.shots import UnknownShotClassifier
from tests.helpers import build_frames, make_video


class FixedLogits(nn.Module):
    """Always predicts one class; records the input shape it was given."""

    def __init__(self, k: int):
        super().__init__()
        self.k, self.shapes = k, []
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        out = torch.zeros(x.shape[0], len(MERGED_CLASSES))
        out[:, self.k] = 5.0
        return out


def frames_with_players(n=60):
    frames = build_frames(n, near_bbox=(70, 55, 90, 88), far_bbox=(72, 12, 88, 34))
    kp = np.zeros((17, 3))
    kp[:, 0], kp[:, 1], kp[:, 2] = 80, np.linspace(57, 86, 17), 0.9
    frames["near_kpts"] = [kp.reshape(-1).tolist()] * n
    frames["far_kpts"] = [(kp - [0, 44, 0]).reshape(-1).tolist()] * n
    return frames


HITS = pd.DataFrame({"hit_frame": [5, 30, 58], "hitter": ["far", "near", "far"]})


def test_pose_classifier_labels_each_hit(tmp_path):
    model = FixedLogits(MERGED_CLASSES.index("smash"))
    video = make_video(tmp_path / "rally.mp4", n_frames=60)
    labels = PoseShotClassifier(None, model=model, device="cpu").classify(video, frames_with_players(), HITS)
    assert labels == ["smash"] * 3 and model.shapes == [(3, 32, 51)]


def test_classifier_says_unknown_without_hitter_keypoints(tmp_path):
    frames = frames_with_players()
    frames["far_detected"] = False  # the far player is never found
    video = make_video(tmp_path / "rally.mp4", n_frames=60)
    labels = PoseShotClassifier(None, model=FixedLogits(0), device="cpu").classify(video, frames, HITS)
    assert labels == ["unknown", "serve", "unknown"]


def test_hitter_window_blanks_undetected_frames_of_a_consolidated_table():
    # A real frame table keeps its float columns in one block, so pandas hands back a read-only view of the
    # boxes rather than a copy; .copy() consolidates the test table the same way.
    frames = frames_with_players()
    frames.loc[frames["frame"] < 30, "near_detected"] = False
    frames = frames.copy()
    idx, kpts, boxes = hitter_window(frames, hit_frame=30, hitter="near", fps=30.0)
    missing = idx < 30
    assert missing.any() and (~missing).any()
    assert np.isnan(boxes[missing]).all() and np.isnan(kpts[missing]).all()
    assert not np.isnan(boxes[~missing]).any()


def test_video_classifier_crops_clips_from_the_video(tmp_path):
    video = make_video(tmp_path / "rally.mp4", n_frames=60)
    model = FixedLogits(MERGED_CLASSES.index("lob"))
    labels = VideoShotClassifier(None, model=model, device="cpu").classify(video, frames_with_players(), HITS)
    assert labels == ["lob"] * 3 and model.shapes == [(3, 3, 16, 112, 112)]


def test_pipeline_builds_shot_classifier_from_config(tmp_path):
    assert isinstance(make_shot_classifier({"kind": "unknown"}), UnknownShotClassifier)
    ckpt = tmp_path / "pose.pt"
    torch.save({"model": PoseTransformer().state_dict(), "model_kind": "pose", "classes": MERGED_CLASSES}, ckpt)
    assert isinstance(make_shot_classifier({"kind": "pose", "weights": str(ckpt), "device": "cpu"}),
                      PoseShotClassifier)
    with pytest.raises(FileNotFoundError, match="missing_video.pt"):
        make_shot_classifier({"kind": "video", "weights": str(tmp_path / "missing_video.pt")})
    with pytest.raises(ValueError, match="pose"):
        make_shot_classifier({"kind": "video", "weights": str(ckpt), "device": "cpu"})  # wrong checkpoint kind


def test_pipeline_config_reads_the_shots_section(tmp_path):
    import yaml

    from badminton_analyzer import pipeline
    from tests.helpers import CONFIG
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert pipeline.load_pipeline_config(CONFIG).shots == raw.get("shots", {"kind": "unknown"})
    raw.pop("shots", None)
    old = tmp_path / "old.yaml"
    old.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert pipeline.load_pipeline_config(old).shots == {"kind": "unknown"}  # Phase 1-2 configs still load
