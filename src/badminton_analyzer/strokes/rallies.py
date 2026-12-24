"""Rally windows: download only the labelled rallies, and map label frames into each rally clip."""
from pathlib import Path

import pandas as pd

from badminton_analyzer.strokes.table import annotation_fps


def rally_windows(strokes: pd.DataFrame, margin_s: float = 1.0) -> pd.DataFrame:
    """One row per rally: [first hit - margin, last hit + margin] in seconds of the full match video.

    ``strokes`` are raw ShuttleSet rows (any shot type) with match_id, set_id, rally, frame_num, time.
    """
    rows = []
    for match_id, match in strokes.groupby("match_id"):
        fps = annotation_fps(match)
        for (set_id, rally), r in match.groupby(["set_id", "rally"]):
            rows.append({"match_id": match_id, "set_id": set_id, "rally": int(rally),
                         "start_s": max(0.0, r["frame_num"].min() / fps - margin_s),
                         "end_s": r["frame_num"].max() / fps + margin_s, "ann_fps": fps})
    out = pd.DataFrame(rows, columns=["match_id", "set_id", "rally", "start_s", "end_s", "ann_fps"])
    return out.sort_values(["match_id", "start_s"]).reset_index(drop=True)


def section_arg(start_s: float, end_s: float) -> str:
    """yt-dlp --download-sections value for one rally."""
    return f"*{start_s:.3f}-{end_s:.3f}"


def clip_name(start_s: float) -> str:
    """File name of a rally clip; matches yt-dlp's output template %(section_start)09.3f.mp4."""
    return f"{start_s:09.3f}.mp4"


def resolve_clip_paths(manifest: pd.DataFrame, roots: list[Path]) -> pd.DataFrame:
    """Point each manifest row at its clip under ``roots``, wherever an upload put the match folders.

    Clips are found by (match folder name, file name), so an extra or missing folder level (as Kaggle
    sometimes produces when it unpacks a dataset) doesn't matter. Rows whose clip isn't found get
    status "missing"; an ambiguous match raises.
    """
    found: dict[tuple[str, str], list[Path]] = {}
    for root in map(Path, roots):
        for p in root.rglob("*.mp4"):
            found.setdefault((p.parent.name, p.name), []).append(p)
    out = manifest.copy()
    files, statuses = [], []
    for row in out.itertuples(index=False):
        match_folder, name = Path(row.file).parent.name, Path(row.file).name
        hits = found.get((match_folder, name), [])
        if len(hits) > 1:
            raise ValueError(f"clip {row.file} found more than once: {hits}")
        files.append(str(hits[0]) if hits else row.file)
        statuses.append(row.status if hits else "missing")
    out["file"], out["status"] = files, statuses
    return out


def shift_to_clip(table: pd.DataFrame, start_s: float) -> pd.DataFrame:
    """Express stroke frame numbers relative to a clip that starts start_s into the match video."""
    out = table.copy()
    out["frame_num"] = out["frame_num"].astype(float) - start_s * out["ann_fps"].astype(float)
    return out


def download_order(splits: dict[str, list[str]]) -> list[str]:
    """Test matches first, then val, then train: if YouTube cuts the download off, the split is still usable."""
    order: list[str] = []
    for name in ("test", "val", "train"):
        order += [m for m in sorted(splits.get(name, [])) if m not in order]
    return order


def is_bot_block(message: str) -> bool:
    """YouTube's "Sign in to confirm you're not a bot": this IP address is flagged; retrying now won't help."""
    return "confirm you" in message and "not a bot" in message
