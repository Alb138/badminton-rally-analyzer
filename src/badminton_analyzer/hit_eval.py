"""Score the rule-based hit detector against ShuttleSet's labelled hit frames (and which side hit)."""
import math
from pathlib import Path

import pandas as pd

from badminton_analyzer.court import NET_Y_M, CourtCalibration, calibrate, image_to_court
from badminton_analyzer.strokes.extract import LABEL_SIZE
from badminton_analyzer.strokes.table import video_frame

CORNERS = ("upleft", "upright", "downright", "downleft")


def match_hits(pred: list[int], true: list[int], tolerance: int) -> tuple[int, int, int, list[tuple[int, int]]]:
    """One-to-one matching, closest pairs first, within ``tolerance`` frames: (tp, fp, fn, (pred, true) pairs)."""
    candidates = sorted((abs(p - t), i, j) for i, p in enumerate(pred) for j, t in enumerate(true)
                        if abs(p - t) <= tolerance)
    used_p, used_t, pairs = set(), set(), []
    for _, i, j in candidates:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            pairs.append((pred[i], true[j]))
    pairs.sort()
    return len(pairs), len(pred) - len(pairs), len(true) - len(pairs), pairs


def hitter_side(court_y: float) -> str:
    """'near' (bottom of the image) past the net, 'far' before it; '' when unknown."""
    if not math.isfinite(court_y):
        return ""
    return "near" if court_y > NET_Y_M else "far"


def calibration_from_corners(row, width: int, height: int) -> CourtCalibration:
    """Court calibration from a homography.csv row (corners in 1280x720 pixels), scaled to the clip size."""
    sx, sy = width / LABEL_SIZE[0], height / LABEL_SIZE[1]
    return calibrate([(float(row[f"{c}_x"]) * sx, float(row[f"{c}_y"]) * sy) for c in CORNERS])


def true_hits_for_rally(rally: pd.DataFrame, ann_fps: float, clip_start_s: float, clip_fps: float,
                        calibration: CourtCalibration, width: int, height: int) -> tuple[list[int], list[str]]:
    """Labelled hit frames inside a rally clip, and the side of the court each hitter stood on."""
    frames = [video_frame(f - clip_start_s * ann_fps, ann_fps, clip_fps) for f in rally["frame_num"]]
    pts = rally[["player_location_x", "player_location_y"]].to_numpy(dtype=float)
    pts = pts * [width / LABEL_SIZE[0], height / LABEL_SIZE[1]]
    court = image_to_court(calibration, pts)
    return frames, [hitter_side(y) for y in court[:, 1]]


def _ints(s) -> list[int]:
    return [int(v) for v in s.split()] if isinstance(s, str) else []


def _words(s) -> list[str]:
    return s.split() if isinstance(s, str) else []


EVAL_COLUMNS = ["match_id", "set_id", "rally", "true_frames", "true_sides", "pred_frames", "pred_hitters", "error"]


def share_of_matches(manifest: pd.DataFrame, part: int, of: int) -> list[str]:
    """The matches for one of ``of`` computers (``part`` counts from 1): whole matches, about the same number of frames each."""
    shares: list[list[str]] = [[] for _ in range(of)]
    work = [0] * of
    frames = manifest.groupby("match_id")["clip_frames"].sum()
    for match in sorted(frames.index, key=lambda m: (-frames[m], m)):
        i = work.index(min(work))
        shares[i].append(match)
        work[i] += frames[match]
    return sorted(shares[part - 1])


def table_path(folder: Path, match_id: str, set_id: str, rally) -> Path:
    return Path(folder) / match_id / f"{set_id}_{rally}.parquet"


def redetect(rows: pd.DataFrame, tables: Path, params) -> pd.DataFrame:
    """The same rallies with hits found again from their saved tables, to try a rule without the videos or a GPU."""
    from badminton_analyzer.hits import find_hits

    out = rows.copy()
    for i, r in rows[rows["error"] == ""].iterrows():
        t = pd.read_parquet(table_path(tables, r["match_id"], r["set_id"], r["rally"]))
        hits = find_hits(t, float(t["fps"].iloc[0]), int(t["height"].iloc[0]), params)
        out.loc[i, ["pred_frames", "pred_hitters"]] = [" ".join(map(str, hits["hit_frame"])), " ".join(hits["hitter"])]
    return out


def evaluate_rallies(manifest: pd.DataFrame, clips_root: Path, strokes: pd.DataFrame, homography: pd.DataFrame,
                     tracker, pose, cfg, out_csv: Path, progress=print, tables: Path | None = None) -> pd.DataFrame:
    """Run tracker + pose + hit detection on each rally clip; one hits_eval.csv row per rally.

    Rows already in ``out_csv`` are kept and skipped (so a stopped run can continue). Sides are written
    as near / far / ? (unknown), space-separated, aligned with the frames. With ``tables``, each rally's frames
    table is saved there for ``redetect``.
    """
    from badminton_analyzer.hits import find_hits
    from badminton_analyzer.pipeline import build_frames_table
    from badminton_analyzer.strokes.table import annotation_fps
    from badminton_analyzer.video_io import read_video_meta

    out_csv = Path(out_csv)
    done = pd.read_csv(out_csv, dtype=str, keep_default_na=False) if out_csv.exists() else pd.DataFrame(
        columns=EVAL_COLUMNS)
    seen = set(zip(done["match_id"], done["set_id"], done["rally"].astype(str)))
    rows = done.to_dict("records")
    fps_of = {m: annotation_fps(g) for m, g in strokes.groupby("match_id")}
    todo = [r for r in manifest.itertuples(index=False)
            if r.status == "ok" and (r.match_id, r.set_id, str(r.rally)) not in seen]
    for n, r in enumerate(todo, start=1):
        rally = strokes[(strokes["match_id"] == r.match_id) & (strokes["set_id"] == r.set_id)
                        & (strokes["rally"] == r.rally)].sort_values("frame_num")
        clip = Path(r.file) if Path(r.file).is_absolute() else Path(clips_root) / r.file
        row = {"match_id": r.match_id, "set_id": r.set_id, "rally": r.rally, "true_frames": "", "true_sides": "",
               "pred_frames": "", "pred_hitters": "", "error": ""}
        try:
            meta = read_video_meta(clip)
            cal = calibration_from_corners(homography.loc[r.match_id], meta.width, meta.height)
            true, sides = true_hits_for_rally(rally, fps_of[r.match_id], r.start_s, meta.fps, cal,
                                              meta.width, meta.height)
            frames = build_frames_table(clip, cal, tracker, pose, cfg)
            if tables:
                path = table_path(tables, r.match_id, r.set_id, r.rally)
                path.parent.mkdir(parents=True, exist_ok=True)
                frames.assign(fps=meta.fps, height=meta.height).to_parquet(path, index=False)
            hits = find_hits(frames, meta.fps, meta.height, cfg.hits)
            row.update(true_frames=" ".join(map(str, true)), true_sides=" ".join(s or "?" for s in sides),
                       pred_frames=" ".join(map(str, hits["hit_frame"])), pred_hitters=" ".join(hits["hitter"]))
        except Exception as exc:  # one bad clip shouldn't end a multi-hour run; it is reported
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
        pd.DataFrame(rows, columns=EVAL_COLUMNS).to_csv(out_csv, index=False)  # saved as it goes
        if progress:
            progress(f"{n}/{len(todo)} {r.match_id} {r.set_id} rally {r.rally}: "
                     f"{len(_ints(row['pred_frames']))} detected, {len(_ints(row['true_frames']))} labelled"
                     + (f" ({row['error']})" if row["error"] else ""))
    return pd.DataFrame(rows, columns=EVAL_COLUMNS)


def score_hits(rows: pd.DataFrame, tolerance: int) -> dict:
    """Totals over rallies (hits_eval.csv rows): precision, recall, F1, and hitter accuracy on matched pairs."""
    tp = fp = fn = right = judged = 0
    for r in rows.itertuples(index=False):
        pred, true = _ints(r.pred_frames), _ints(r.true_frames)
        who = dict(zip(pred, _words(r.pred_hitters)))
        side = dict(zip(true, _words(r.true_sides)))
        t, f, n, pairs = match_hits(pred, true, tolerance)
        tp, fp, fn = tp + t, fp + f, fn + n
        for p, q in pairs:
            if side.get(q) in ("near", "far"):
                judged += 1
                right += who.get(p) == side[q]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "hitter_accuracy": right / judged if judged else float("nan"), "hitter_pairs": judged}
