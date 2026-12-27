"""Run the pipeline on the public page's example rallies, and cut the README's demo GIF from one of them.

uv run python scripts/make_examples.py     # needs the NYCU data and the model weights
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
import yaml

from badminton_analyzer.court import load_calibration
from badminton_analyzer.pipeline import build_default_components, load_pipeline_config, run_pipeline

SHOWN = ("annotated.mp4", "report.png", "stats.json")


def make_gif(video: Path, out: Path, start_s: float, seconds: float, width: int, fps: int) -> None:
    chain = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
             "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-ss", str(start_s), "-t", str(seconds),
                    "-i", str(video), "-filter_complex", chain, str(out)], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, default=Path("configs/examples.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/space/examples"))
    parser.add_argument("--gif", type=Path, default=Path("docs/demo.gif"))
    args = parser.parse_args()

    spec = yaml.safe_load(args.examples.read_text(encoding="utf-8"))
    cfg = load_pipeline_config(args.config)
    components = build_default_components(cfg)
    for e in spec["examples"]:
        work = args.out.parent / "runs" / e["id"]
        run_pipeline(Path(e["video"]), load_calibration(Path(e["calibration"])), work, *components, cfg)
        (args.out / e["id"]).mkdir(parents=True, exist_ok=True)
        for name in SHOWN:
            shutil.copyfile(work / name, args.out / e["id"] / name)
        stats = json.loads((work / "stats.json").read_text(encoding="utf-8"))
        print(f"{e['title']}: {stats['n_shots']} shots found in {stats['duration_s']} s", flush=True)
    listed = [{"id": e["id"], "title": e["title"]} for e in spec["examples"]]
    (args.out / "examples.json").write_text(json.dumps(listed, indent=2) + "\n", encoding="utf-8")

    gif = dict(spec["gif"])
    make_gif(args.out / gif.pop("example") / "annotated.mp4", args.gif, **gif)
    print(f"{args.gif}: {args.gif.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
