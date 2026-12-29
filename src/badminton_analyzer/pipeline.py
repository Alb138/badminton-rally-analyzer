"""End-to-end pipeline: rally clip -> frames/shots tables, stats JSON, report picture and annotated video.

CLI: badminton-analyze VIDEO --calib CAL.json [--out DIR] [--config configs/pipeline.yaml]
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from badminton_analyzer.court import CourtCalibration, load_calibration
from badminton_analyzer.hits import HitParams, find_hits
from badminton_analyzer.pose import PoseEstimator, YoloPoseEstimator, extract_players
from badminton_analyzer.render import RenderParams, render_video
from badminton_analyzer.report import draw_report
from badminton_analyzer.schema import validate_frames, validate_shots
from badminton_analyzer.shots import ShotClassifier, build_shots_table
from badminton_analyzer.stats import rally_stats
from badminton_analyzer.tracking.base import ShuttleTracker
from badminton_analyzer.tracking.factory import make_tracker
from badminton_analyzer.video_io import read_video_meta


@dataclass(frozen=True)
class PipelineConfig:
    tracker: dict
    pose: dict
    hits: object  # HitModelParams (kind: model) or HitParams (kind: rule)
    render: RenderParams
    shots: dict = field(default_factory=lambda: {"kind": "unknown"})  # kind: unknown | pose | video, weights


@dataclass(frozen=True)
class PipelineOutputs:
    frames_path: Path
    shots_path: Path
    stats_path: Path
    report_path: Path
    video_path: Path


def _hit_params(raw: dict):
    kind = raw.pop("kind", "rule")
    if kind == "rule":
        return HitParams(**raw)
    if kind == "model":
        from badminton_analyzer.hitmodel.model import HitModelParams  # torch-heavy; only when needed

        return HitModelParams(**raw)
    raise ValueError(f"hits.kind must be model or rule, not {kind!r}")


def load_pipeline_config(path: Path) -> PipelineConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PipelineConfig(
        tracker=raw["tracker"],
        pose=raw["pose"],
        hits=_hit_params(dict(raw["hits"])),
        render=RenderParams(**raw["render"]),
        shots=raw.get("shots") or {"kind": "unknown"},
    )


def build_default_components(cfg: PipelineConfig) -> tuple[ShuttleTracker, PoseEstimator, ShotClassifier]:
    pose = YoloPoseEstimator.from_config(cfg.pose)
    from badminton_analyzer.shotmodels.classifier import make_shot_classifier  # torch-heavy; only when needed

    return make_tracker(cfg.tracker), pose, make_shot_classifier(cfg.shots)


def _merge_shuttle(frames: pd.DataFrame, shuttle: pd.DataFrame) -> pd.DataFrame:
    """Copy tracker output into the shuttle_* columns; rows past the decoded frames are dropped."""
    s = shuttle[(shuttle["frame"] >= 0) & (shuttle["frame"] < len(frames))]
    idx = s["frame"].to_numpy()
    frames.loc[idx, "shuttle_visible"] = s["visible"].astype(bool).to_numpy()
    frames.loc[idx, "shuttle_x"] = s["x"].to_numpy(dtype=float)
    frames.loc[idx, "shuttle_y"] = s["y"].to_numpy(dtype=float)
    return frames


def build_frames_table(video_path: Path, calibration: CourtCalibration, tracker: ShuttleTracker,
                       pose: PoseEstimator, cfg: PipelineConfig) -> pd.DataFrame:
    """Per-frame table: shuttle from the tracker, players (boxes, keypoints, court positions) from pose."""
    video_path = Path(video_path)
    shuttle = tracker.track(video_path)  # first: the stage most likely to reject an input
    frames = extract_players(
        video_path, pose, calibration, float(cfg.pose["side_margin_m"]), float(cfg.pose["end_margin_m"])
    )
    frames = _merge_shuttle(frames, shuttle)
    validate_frames(frames)
    return frames


def analyze_rally(video_path: Path, calibration: CourtCalibration, tracker: ShuttleTracker, pose: PoseEstimator,
                  shot_classifier: ShotClassifier, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The part that runs the models: the frames and shots tables. Writes nothing."""
    video_path = Path(video_path)
    meta = read_video_meta(video_path)
    frames = build_frames_table(video_path, calibration, tracker, pose, cfg)
    hits = find_hits(frames, meta.fps or 30.0, meta.height, cfg.hits)
    shots = build_shots_table(frames, hits, shot_classifier.classify(video_path, frames, hits))
    validate_shots(shots)
    return frames, shots


def write_outputs(video_path: Path, frames: pd.DataFrame, shots: pd.DataFrame, out_dir: Path,
                  cfg: PipelineConfig) -> PipelineOutputs:
    """Everything saved for a rally, from its two tables. Needs no models and no GPU."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = PipelineOutputs(
        frames_path=out_dir / "frames.parquet",
        shots_path=out_dir / "shots.parquet",
        stats_path=out_dir / "stats.json",
        report_path=out_dir / "report.png",
        video_path=out_dir / "annotated.mp4",
    )
    frames.to_parquet(outputs.frames_path, index=False)
    shots.to_parquet(outputs.shots_path, index=False)
    stats = rally_stats(frames, shots, read_video_meta(video_path).fps or 30.0)
    outputs.stats_path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    render_video(video_path, frames, shots, outputs.video_path, cfg.render)
    draw_report(frames, shots, stats, outputs.report_path)
    return outputs


def run_pipeline(
    video_path: Path,
    calibration: CourtCalibration,
    out_dir: Path,
    tracker: ShuttleTracker,
    pose: PoseEstimator,
    shot_classifier: ShotClassifier,
    cfg: PipelineConfig,
) -> PipelineOutputs:
    frames, shots = analyze_rally(video_path, calibration, tracker, pose, shot_classifier, cfg)
    return write_outputs(video_path, frames, shots, out_dir, cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="badminton-analyze", description="Analyze one singles rally clip.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--calib", type=Path, required=True, help="court calibration JSON (scripts/calibrate_court.py)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: outputs/<video stem>)")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    args = parser.parse_args(argv)

    cfg = load_pipeline_config(args.config)
    tracker, pose, classifier = build_default_components(cfg)
    out_dir = args.out or Path("outputs") / args.video.stem
    outputs = run_pipeline(args.video, load_calibration(args.calib), out_dir, tracker, pose, classifier, cfg)
    for path in (outputs.video_path, outputs.report_path, outputs.stats_path, outputs.frames_path, outputs.shots_path):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
