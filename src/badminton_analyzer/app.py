"""Gradio app: upload a rally clip, click the 4 court corners, get the annotated video and a rally report.

Run it locally: uv run python -m badminton_analyzer.app
The public page (space/app.py) is this same app, with finished examples and limits on uploads.
"""
import functools
import json
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from badminton_analyzer.court import calibrate
from badminton_analyzer.pipeline import (
    analyze_rally, build_default_components, load_pipeline_config, write_outputs,
)
from badminton_analyzer.video_io import count_frames, iter_frames, read_video_meta

DEFAULT_CONFIG = "configs/pipeline.yaml"
DEFAULT_OUTPUT = Path("outputs/app")
MARKER_COLOR = (255, 40, 40)  # RGB


@dataclass(frozen=True)
class Limits:
    """What the public page accepts, to keep one visitor from using up the shared GPU time."""

    max_frames: int = 600
    max_height: int = 1080


@dataclass(frozen=True)
class Example:
    title: str
    video: str
    report: str
    stats: dict


def load_examples(folder: Path) -> list[Example]:
    """Finished rallies listed in folder/examples.json, each in its own subfolder."""
    listed = json.loads((Path(folder) / "examples.json").read_text(encoding="utf-8"))
    return [Example(e["title"], str(Path(folder) / e["id"] / "annotated.mp4"), str(Path(folder) / e["id"] / "report.png"),
                    json.loads((Path(folder) / e["id"] / "stats.json").read_text(encoding="utf-8"))) for e in listed]


def check_clip(video_path: str, limits: Limits | None) -> str | None:
    """Why this clip can't be analyzed, in words for the visitor, or None when it can.

    Without limits (the local app), it only has to be a video.
    """
    try:
        meta = read_video_meta(Path(video_path))
        n = meta.n_frames
        if limits is None:
            n = count_frames(Path(video_path), 1)
        elif n <= limits.max_frames:  # containers can understate or omit their length
            n = count_frames(Path(video_path), limits.max_frames + 1)
    except (OSError, ValueError):
        n = 0
    if n == 0:
        return "That file can't be read as a video. Try an MP4."
    if limits is None:
        return None
    if n > limits.max_frames:
        fps = meta.fps if 1 <= meta.fps <= 240 else 30  # some containers state no usable speed
        return (f"This clip is too long: the limit is {limits.max_frames} frames, which is {limits.max_frames / fps:.0f} "
                f"seconds at this clip's {fps:.0f} frames a second. Trim it to one rally and upload it again.")
    if min(meta.width, meta.height) > limits.max_height:
        return (f"This clip is too large ({meta.width}×{meta.height}): the limit is {limits.max_height}p. "
                "Save it at a lower resolution and upload it again.")
    return None


def clear_old(folder: Path, max_age_s: float) -> None:
    """Delete result folders older than max_age_s."""
    cutoff = time.time() - max_age_s
    for path in Path(folder).glob("*/"):
        if path.stat().st_mtime < cutoff:
            shutil.rmtree(path, ignore_errors=True)


def clear_partial_uploads(folder: Path, max_age_s: float) -> None:
    """Delete uploads that never finished, such as when the visitor left.

    Gradio writes an upload to a loose tmp* file, moves it into a folder once it is complete, and only ever clears
    the folders.
    """
    cutoff = time.time() - max_age_s
    for path in Path(folder).glob("tmp*"):
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)


def clean_regularly(folder: Path, max_age_s: float, every_s: float = 600, uploads: Path | None = None) -> None:
    """Keep clearing old results, and unfinished uploads, in the background, so they go even when nobody visits."""
    def loop():
        while True:
            for clear, path in ((clear_old, folder), (clear_partial_uploads, uploads)):
                try:
                    if path:
                        clear(path, max_age_s)
                except OSError as exc:  # a file in use or already gone; the next round tries again
                    print(f"could not clear {path}: {exc}")
            time.sleep(every_s)

    threading.Thread(target=loop, daemon=True).start()


def add_corner(points: list[tuple[int, int]], xy: tuple[int, int]) -> list[tuple[int, int]]:
    points = [tuple(p) for p in points]
    return points if len(points) >= 4 else [*points, (int(xy[0]), int(xy[1]))]


def draw_corner_markers(frame_rgb: np.ndarray, points) -> np.ndarray:
    out = frame_rgb.copy()
    radius = max(4, out.shape[1] // 150)
    for i, (x, y) in enumerate(points):
        cv2.circle(out, (int(x), int(y)), radius, MARKER_COLOR, -1)
        cv2.putText(out, str(i + 1), (int(x) + radius + 2, int(y) - radius), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.4, out.shape[1] / 1600), MARKER_COLOR, 2, cv2.LINE_AA)
    return out


def frame_at(video_path: str, index: int) -> np.ndarray:
    """RGB frame at ``index`` (or the last frame if the clip is shorter).

    Broadcast clips often open on a replay camera, so the user picks the frame to calibrate on.
    """
    frame = None
    for i, frame in enumerate(iter_frames(Path(video_path))):
        if i >= index:
            break
    if frame is None:
        raise ValueError(f"could not read a frame from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@functools.lru_cache(maxsize=2)
def get_components(config_path: str):
    return build_default_components(load_pipeline_config(Path(config_path)))


def detect(video_path: str, points, config_path: str):
    """The model part of the pipeline: (frames, shots). The public page runs only this on the GPU."""
    return analyze_rally(Path(video_path), calibrate(points), *get_components(config_path),
                         load_pipeline_config(Path(config_path)))


def analyze(video_path: str, points, config_path: str, output_root: Path = DEFAULT_OUTPUT, detect_fn: Callable = detect,
            limits: Limits | None = None) -> tuple[str | None, str | None, dict | None, str]:
    if not video_path:
        return None, None, None, "Upload a rally clip first."
    if len(points) < 4:
        return None, None, None, f"Click all 4 court corners first ({len(points)}/4)."
    if limits and (problem := check_clip(video_path, limits)):
        return None, None, None, problem
    try:
        calibrate(points)  # badly placed corners are refused here, before any GPU time
        frames, shots = detect_fn(video_path, points, str(config_path))
        Path(output_root).mkdir(parents=True, exist_ok=True)
        # A unique folder: two visitors can upload the same file name in the same second.
        out_dir = Path(tempfile.mkdtemp(prefix=f"{time.strftime('%Y%m%d-%H%M%S')}-{Path(video_path).stem}-", dir=output_root))
        outputs = write_outputs(Path(video_path), frames, shots, out_dir, load_pipeline_config(Path(config_path)))
        stats = json.loads(outputs.stats_path.read_text(encoding="utf-8"))
    except gr.Error:  # already written for the visitor, such as used-up GPU time
        raise
    except Exception as exc:  # shown to the user instead of crashing the app
        return None, None, None, f"Error: {exc}"
    done = f"Done: {stats['n_shots']} shots found in {stats['duration_s']} s of video."
    return str(outputs.video_path), str(outputs.report_path), stats, done


def _results(kind: str, example: Example | None = None):
    """The annotated video, the report and the raw numbers, side by side; empty or showing an example."""
    with gr.Row():
        video = gr.Video(label=f"{kind} rally", value=example and example.video, interactive=False)
        report = gr.Image(label=f"{kind} report", value=example and example.report, show_label=False, type="filepath",
                          interactive=False)
    with gr.Accordion("Raw numbers", open=False):
        stats = gr.JSON(label=f"{kind} stats", value=example and example.stats)
    return [video, report, stats]


def _example_tab(examples: Sequence[Example], note: str) -> None:
    if note:
        gr.Markdown(note)
    by_title = {e.title: e for e in examples}
    pick = gr.Radio(list(by_title), value=examples[0].title, label="Example")
    results = _results("Example", examples[0])
    pick.input(lambda title: (by_title[title].video, by_title[title].report, by_title[title].stats), inputs=pick,
               outputs=results)


# Each corner sends a new picture, and Gradio drops clicks on it until it has loaded: hold them until then.
HOLD_EARLY_CLICKS = """() => document.addEventListener("click", (e) => {
    const img = e.target;
    if (!img.matches?.("#court-picture img") || img.naturalWidth) return;
    e.stopImmediatePropagation();
    const was = img.getBoundingClientRect();
    img.addEventListener("load", () => {
        const now = img.getBoundingClientRect();  // the page may have scrolled
        img.dispatchEvent(new MouseEvent("click", {bubbles: true, clientX: e.clientX - was.x + now.x, clientY: e.clientY - was.y + now.y}));
    }, {once: true});
}, true)"""


def _upload_tab(run: Callable, note: str, limits: Limits | None, keep_s: int | None) -> None:
    gr.Markdown("Upload a singles rally clip, click the 4 outer corners of the court (where the outermost lines meet), then "
                "Analyze." + (f" {note}" if note else ""))
    points = gr.State([])
    base_frame = gr.State(None, time_to_live=keep_s)
    with gr.Row():
        video_in = gr.Video(label="Rally clip", sources=["upload"])
        with gr.Column():
            frame_img = gr.Image(label="Click the 4 outer court corners", type="numpy", interactive=False,
                                 elem_id="court-picture")
            frame_slider = gr.Slider(0, 1, value=0, step=1, label="Calibration frame (pick one showing the main court view)")
    with gr.Row():
        reset_btn = gr.Button("Reset corners")
        analyze_btn = gr.Button("Analyze", variant="primary")
    status = gr.Markdown()
    results = _results("Annotated")

    def on_upload(video_path):
        nothing = (None, None, None)  # the last clip's results would look like this one's
        problem = check_clip(video_path, limits) if video_path else ""
        if not video_path or problem:
            return None, None, [], problem, gr.Slider(maximum=1, value=0), *nothing
        frame = frame_at(video_path, 0)
        n = read_video_meta(Path(video_path)).n_frames
        last = max((n if n > 0 else count_frames(Path(video_path), 10**9)) - 1, 1)  # some containers don't state it
        return frame, frame, [], "Click the 4 outer court corners (0/4).", gr.Slider(maximum=last, value=0), *nothing

    def on_frame(video_path, index):
        if not video_path:
            return None, None, [], "Upload a rally clip first."
        frame = frame_at(video_path, int(index))
        return frame, frame, [], f"Frame {int(index)}: click the 4 outer court corners (0/4)."

    def on_click(base, pts, evt: gr.SelectData):
        if base is None:
            return None, pts, "Upload a rally clip first."
        pts = add_corner(pts, tuple(evt.index))
        return draw_corner_markers(base, pts), pts, f"Corners: {len(pts)}/4"

    analysis = analyze_btn.click(run, inputs=[video_in, points], outputs=[*results, status])
    # A new clip stops the analysis of the last one, whose results would otherwise appear under it.
    video_in.change(on_upload, inputs=video_in, outputs=[frame_img, base_frame, points, status, frame_slider, *results],
                    cancels=[analysis])
    frame_slider.release(on_frame, inputs=[video_in, frame_slider], outputs=[frame_img, base_frame, points, status])
    # A click made before the last corner shows, about a second on the public page, must count too: by default it is
    # dropped, or lands on the loading layer over the picture.
    frame_img.select(on_click, inputs=[base_frame, points], outputs=[frame_img, points, status], trigger_mode="multiple",
                     show_progress="hidden")
    reset_btn.click(lambda base: (base, [], "Corners reset (0/4)."), inputs=base_frame, outputs=[frame_img, points, status])


def build_app(config_path: str = DEFAULT_CONFIG, detect_fn: Callable = detect, limits: Limits | None = None,
              examples: Sequence[Example] = (), intro: str = "", example_note: str = "", note: str = "",
              output_root: Path = DEFAULT_OUTPUT, keep_s: int | None = None) -> gr.Blocks:
    """The app. With examples, it opens on them and moves uploads to a second tab.

    ``keep_s`` makes Gradio delete its copies of uploads and results after that many seconds; the results in
    ``output_root``, and uploads that never finished, are cleared by ``clean_regularly``.
    """
    def run(video_path, points):
        return analyze(video_path, points, config_path, output_root, detect_fn, limits)

    with gr.Blocks(title="Badminton Rally Analyzer", delete_cache=(600, keep_s) if keep_s else None) as demo:
        gr.Markdown("# Badminton Rally Analyzer" + (f"\n{intro}" if intro else ""))
        if examples:
            with gr.Tab("See an example"):
                _example_tab(examples, example_note)
            with gr.Tab("Analyze your own clip"):
                _upload_tab(run, note, limits, keep_s)
        else:
            _upload_tab(run, note, limits, keep_s)
        demo.load(None, js=HOLD_EARLY_CLICKS)
    return demo


def main() -> None:
    build_app().launch()


if __name__ == "__main__":
    main()
