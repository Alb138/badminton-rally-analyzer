import numpy as np
import pandas as pd
import pytest
import torch

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.shotmodels.data import ClipStrokes, PoseStrokes, class_weights, load_split
from badminton_analyzer.shotmodels.pose_model import PoseTransformer
from badminton_analyzer.strokes.store import save_match
from badminton_analyzer.strokes.table import TABLE_COLUMNS


def write_match(folder, match, labels, seed=0):
    rng = np.random.default_rng(seed)
    n = len(labels)
    table = pd.DataFrame([{c: None for c in TABLE_COLUMNS} | {"stroke_id": f"{match}|set1|1|{i}", "match_id": match,
                                                              "label": lab, "shot_class": MERGED_CLASSES[lab]}
                          for i, lab in enumerate(labels)], columns=TABLE_COLUMNS)
    kp = np.zeros((n, 32, 17, 3), np.float32)
    kp[..., :2] = rng.uniform(100, 300, (n, 32, 17, 2))
    kp[..., 2] = 0.9
    boxes = np.tile(np.array([100, 100, 300, 400], np.float32), (n, 32, 1))
    clips = [[np.full((128, 128, 3), 40 * (i % 5), np.uint8) for _ in range(16)] for i in range(n)]
    save_match(folder / match, table, kp, boxes, clips)


@pytest.fixture
def items(tmp_path):
    write_match(tmp_path, "M1", [0, 2, 2])
    write_match(tmp_path, "M2", [5])
    return load_split(tmp_path, ["M1", "M2"])


def test_load_split_lists_every_stroke(items):
    assert len(items) == 4 and items[0][1] == 0 and items[-1][0].name == "M2"


def test_pose_dataset_shapes_and_flip_is_seeded(items):
    ds = PoseStrokes(items, augment=True, seed=1)
    x, y, sid = ds[1]
    assert x.shape == (32, 51) and x.dtype == np.float32 and y == 2 and sid == "M1|set1|1|1"
    ds.set_epoch(0)
    a = ds[1][0]
    ds.set_epoch(0)
    assert np.array_equal(a, ds[1][0])  # same epoch -> same augmentation


def test_pose_dataset_without_augmentation_is_normalised(items):
    x, _, _ = PoseStrokes(items)[0]
    assert np.abs(x.reshape(32, 17, 3)[..., :2]).max() < 1.0  # positions relative to hips, in box heights


def test_clip_dataset_normalised_shape(items):
    x, y, _ = ClipStrokes(items)[0]
    assert x.shape == (3, 16, 112, 112) and x.dtype == np.float32 and y == 0
    xa, _, _ = ClipStrokes(items, augment=True)[0]
    assert xa.shape == (3, 16, 112, 112)


def test_pose_transformer_logits():
    assert PoseTransformer()(torch.zeros(2, 32, 51)).shape == (2, 8)


def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([0, 0, 0, 1]), 2)
    assert w[1] > w[0] and torch.isclose(w.mean(), torch.tensor(1.0))
