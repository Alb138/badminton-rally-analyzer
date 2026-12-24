import json

import numpy as np
import pandas as pd
import pytest
import torch

from badminton_analyzer.shotmodels.metrics import confusion, macro_f1, per_class_f1
from badminton_analyzer.shotmodels.train import ShotTrainConfig, train_shots
from badminton_analyzer.shotmodels.video_model import build_video_model
from tests.test_shotmodels import write_match


def test_macro_f1_averages_classes_equally():
    assert macro_f1(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0]), 2) == pytest.approx((6 / 7 + 0) / 2)


def test_per_class_f1_ignores_classes_absent_from_both():
    f1 = per_class_f1(np.array([0, 1]), np.array([0, 1]), 3)
    assert f1[:2] == [1.0, 1.0] and np.isnan(f1[2])
    assert macro_f1(np.array([0, 1]), np.array([0, 1]), 3) == 1.0


def test_confusion_rows_are_true_labels():
    assert confusion(np.array([0, 1, 1]), np.array([0, 0, 1]), 2).tolist() == [[1, 0], [1, 1]]


@pytest.fixture
def data(tmp_path):
    for k, m in enumerate(["M1", "M2", "M3"]):
        write_match(tmp_path / "strokes", m, [0, 1, 2, 3, 4, 5, 6, 7, k], seed=k)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["M1"], "val": ["M2"], "test": ["M3"]}), encoding="utf-8")
    return tmp_path / "strokes", splits


@pytest.mark.parametrize("model, epochs, max_items, n_test", [("pose", 2, None, 9), ("video", 1, 4, 4)])
def test_training_writes_checkpoint_metrics_and_predictions(tmp_path, data, model, epochs, max_items, n_test):
    best = train_shots(ShotTrainConfig(data[0], data[1], tmp_path / "run", model=model, epochs=epochs, batch_size=4,
                                       num_workers=0, amp=False, device="cpu", pretrained=False,
                                       max_items=max_items))
    assert best.exists()
    metrics = pd.read_csv(tmp_path / "run" / "metrics.csv")
    assert list(metrics.columns) == ["epoch", "train_loss", "val_macro_f1", "val_accuracy", "seconds"]
    assert len(metrics) == epochs
    p = pd.read_csv(tmp_path / "run" / "predictions_test.csv")
    assert len(p) == n_test and set(p.columns) >= {"stroke_id", "match_id", "label", "pred", "p_0", "p_7"}
    assert np.allclose(p[[f"p_{k}" for k in range(8)]].sum(axis=1), 1.0, atol=1e-4)
    assert (tmp_path / "run" / "predictions_val.csv").exists()
    assert json.loads((tmp_path / "run" / "config.json").read_text(encoding="utf-8"))["model"] == model


def test_resumes_from_last_checkpoint(tmp_path, data):
    cfg = dict(data_dir=data[0], splits_path=data[1], out_dir=tmp_path / "run", model="pose", batch_size=4,
               num_workers=0, amp=False, device="cpu")
    train_shots(ShotTrainConfig(**cfg, epochs=1))
    train_shots(ShotTrainConfig(**cfg, epochs=2))
    assert pd.read_csv(tmp_path / "run" / "metrics.csv")["epoch"].tolist() == [1, 2]


def test_video_model_runs_untrained_on_cpu():
    m = build_video_model(pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(1, 3, 16, 112, 112)).shape == (1, 8)


def test_overlapping_splits_refused(tmp_path, data):
    leaky = tmp_path / "leaky.json"
    leaky.write_text(json.dumps({"train": ["M1", "M2"], "val": ["M2"], "test": ["M3"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="M2"):
        train_shots(ShotTrainConfig(data[0], leaky, tmp_path / "r", model="pose", epochs=1, num_workers=0,
                                    device="cpu"))


def test_excluded_matches_are_left_out_of_every_split(tmp_path, data, capsys):
    write_match(data[0], "BAD", [0, 1, 2, 3], seed=9)
    splits = json.loads(data[1].read_text(encoding="utf-8"))
    splits["train"].append("BAD")
    data[1].write_text(json.dumps(splits), encoding="utf-8")
    exclude = tmp_path / "excluded.yaml"
    exclude.write_text("# reasons\nBAD: the video does not line up with the labels\n", encoding="utf-8")
    train_shots(ShotTrainConfig(data[0], data[1], tmp_path / "run", model="pose", epochs=1, batch_size=4,
                                num_workers=0, amp=False, device="cpu", exclude_path=exclude))
    assert "strokes: train 9," in capsys.readouterr().out  # M1 only, not BAD's 4
    assert json.loads((tmp_path / "run" / "config.json").read_text(encoding="utf-8"))["excluded"] == ["BAD"]


def test_augmentation_changes_between_epochs_with_worker_processes(data):
    # Worker processes hold their own copy of the dataset; a new epoch must still reach them.
    from badminton_analyzer.shotmodels.data import PoseStrokes, load_split
    from badminton_analyzer.shotmodels.train import make_train_loader
    cfg = ShotTrainConfig(data[0], data[1], data[0].parent / "run", model="pose", batch_size=4, num_workers=1)
    ds = PoseStrokes(load_split(data[0], ["M1", "M2", "M3"]), augment=True, seed=0)
    loader = make_train_loader(ds, cfg)
    seen = []
    for epoch in (1, 2):
        ds.set_epoch(epoch)
        seen.append({sid: x for xb, _, sids in loader for x, sid in zip(xb.numpy(), sids)})
    expected = []
    for epoch in (1, 2):  # what the main process would produce for each epoch
        ds.set_epoch(epoch)
        expected.append({sid: ds[k][0] for k, sid in enumerate(ds.stroke_ids)})
    both = set(seen[0]) & set(seen[1])  # the last partial batch is dropped, so a few strokes are missing
    assert len(both) > 10
    for got, want in zip(seen, expected):
        assert all(np.allclose(got[sid], want[sid]) for sid in both)
    assert any(not np.allclose(seen[0][sid], seen[1][sid]) for sid in both)


def test_resuming_refuses_changed_settings(tmp_path, data):
    cfg = dict(data_dir=data[0], splits_path=data[1], out_dir=tmp_path / "run", model="pose", batch_size=4,
               num_workers=0, amp=False, device="cpu")
    train_shots(ShotTrainConfig(**cfg, epochs=1))
    with pytest.raises(ValueError, match="lr"):
        train_shots(ShotTrainConfig(**cfg, epochs=2, lr=3e-4))
    assert json.loads((tmp_path / "run" / "config.json").read_text(encoding="utf-8"))["lr"] == 1e-3
