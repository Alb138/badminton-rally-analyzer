"""Train a shot classifier (pose or video), pick the epoch with the best validation macro-F1, write predictions."""
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from badminton_analyzer.data.shuttleset import MERGED_CLASSES
from badminton_analyzer.data.splits import load_excluded, load_splits
from badminton_analyzer.shotmodels.data import ClipStrokes, PoseStrokes, class_weights, load_split
from badminton_analyzer.shotmodels.metrics import macro_f1
from badminton_analyzer.shotmodels.pose_model import PoseTransformer
from badminton_analyzer.shotmodels.video_model import build_video_model
from badminton_analyzer.tracking.train_tracknet import check_disjoint

N_CLASSES = len(MERGED_CLASSES)
METRIC_COLUMNS = ["epoch", "train_loss", "val_macro_f1", "val_accuracy", "seconds"]
# Settings a resumed run must share with the run that wrote last.pt (epochs may grow).
RESUME_MUST_MATCH = ("model", "batch_size", "lr", "weight_decay", "seed", "pretrained", "max_items", "excluded")


@dataclass
class ShotTrainConfig:
    data_dir: Path
    splits_path: Path
    out_dir: Path
    model: str  # "pose" or "video"
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    num_workers: int = 2
    seed: int = 42
    amp: bool = True
    device: str | None = None
    pretrained: bool = True
    max_items: int | None = None  # per split; for quick checks
    exclude_path: Path | None = None  # YAML 'match_id: reason' of matches left out of every split


def build_model(cfg: ShotTrainConfig) -> nn.Module:
    if cfg.model == "pose":
        return PoseTransformer(n_classes=N_CLASSES)
    if cfg.model == "video":
        return build_video_model(N_CLASSES, pretrained=cfg.pretrained)
    raise ValueError(f"unknown model {cfg.model!r} (pose or video)")


def make_dataset(cfg: ShotTrainConfig, match_ids: list[str], augment: bool):
    items = load_split(cfg.data_dir, sorted(match_ids))
    if cfg.max_items and len(items) > cfg.max_items:
        keep = np.sort(np.random.default_rng(cfg.seed).choice(len(items), cfg.max_items, replace=False))
        items = [items[i] for i in keep]
    cls = PoseStrokes if cfg.model == "pose" else ClipStrokes
    return cls(items, augment=augment, seed=cfg.seed)


def make_train_loader(train_ds, cfg: ShotTrainConfig) -> DataLoader:
    """Shuffled training batches; call train_ds.set_epoch(epoch) before iterating each epoch.

    Workers are started afresh each epoch (no persistent_workers): a persistent worker keeps the dataset copy
    it got in the first epoch, so set_epoch never reaches it and every epoch repeats the same augmentation.
    """
    return DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                      drop_last=len(train_ds) > cfg.batch_size, generator=torch.Generator().manual_seed(cfg.seed))


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


@torch.no_grad()
def predict(model: nn.Module, ds, cfg: ShotTrainConfig, device: torch.device) -> np.ndarray:
    """Class probabilities (N, n_classes), in dataset order."""
    model.eval()
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    out = []
    for x, _, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
            out.append(torch.softmax(model(x.to(device)).float(), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)


def write_predictions(path: Path, ds, probs: np.ndarray) -> None:
    df = pd.DataFrame({"stroke_id": ds.stroke_ids, "match_id": ds.match_ids, "label": ds.labels,
                       "pred": probs.argmax(axis=1) if len(probs) else []})
    for k in range(N_CLASSES):
        df[f"p_{k}"] = probs[:, k].round(5) if len(probs) else []
    df.to_csv(path, index=False)


def train_shots(cfg: ShotTrainConfig) -> Path:
    """Train (resuming from <out_dir>/last.pt if present); returns <out_dir>/best.pt."""
    splits = load_splits(cfg.splits_path)
    check_disjoint(splits)
    excluded = sorted(load_excluded(cfg.exclude_path)) if cfg.exclude_path else []
    splits = {name: [m for m in ids if m not in set(excluded)] for name, ids in splits.items()}
    if excluded:
        print(f"excluded matches: {', '.join(excluded)}", flush=True)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}, "excluded": excluded}
    if (out / "last.pt").exists() and (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
        changed = [k for k in RESUME_MUST_MATCH if saved.get(k) != config[k]]
        if changed:
            raise ValueError(f"{out} holds a run with different {', '.join(changed)}; "
                             "use a new --out-dir (only --epochs may change when resuming)")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds = make_dataset(cfg, splits["train"], augment=True)
    val_ds, test_ds = make_dataset(cfg, splits["val"], False), make_dataset(cfg, splits["test"], False)
    print(f"strokes: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}; device {device}", flush=True)

    model = build_model(cfg).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_ds.labels, N_CLASSES).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")
    loader = make_train_loader(train_ds, cfg)
    total = cfg.epochs * len(loader)
    warmup = min(len(loader), max(1, total // 10))

    start_epoch, step, best_f1, rows = 1, 0, -1.0, []
    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=device, weights_only=True)
        if state["model_kind"] != cfg.model:
            raise ValueError(f"{out} holds a {state['model_kind']} run, not {cfg.model}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, step, best_f1 = state["epoch"] + 1, state["step"], state["best_f1"]
        rows = pd.read_csv(out / "metrics.csv").to_dict("records")
        print(f"resuming after epoch {state['epoch']} (best val macro-F1 {best_f1:.3f})", flush=True)

    for epoch in range(start_epoch, cfg.epochs + 1):
        began = time.time()
        model.train()
        train_ds.set_epoch(epoch)
        losses = []
        for x, y, _ in loader:
            for group in opt.param_groups:
                group["lr"] = cfg.lr * lr_factor(step, total, warmup)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
                loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            step += 1
        probs = predict(model, val_ds, cfg, device)
        pred = probs.argmax(axis=1)
        f1 = macro_f1(val_ds.labels, pred, N_CLASSES) if len(pred) else 0.0
        rows.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5), "val_macro_f1": round(f1, 5),
                     "val_accuracy": round(float((pred == val_ds.labels).mean()) if len(pred) else 0.0, 5),
                     "seconds": round(time.time() - began, 1)})
        pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(out / "metrics.csv", index=False)
        print(", ".join(f"{k} {v}" for k, v in rows[-1].items()), flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "model_kind": cfg.model, "classes": MERGED_CLASSES,
                        "epoch": epoch, "val_macro_f1": f1}, out / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "model_kind": cfg.model, "epoch": epoch, "step": step, "best_f1": best_f1}, out / "last.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"])
    for name, ds in (("val", val_ds), ("test", test_ds)):
        write_predictions(out / f"predictions_{name}.csv", ds, predict(model, ds, cfg, device))
    return out / "best.pt"
