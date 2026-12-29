"""Publish the trained weights and the public page to Hugging Face. Log in first with: uv run hf auth login

  assemble  build the page's folder, to check it locally      uv run python scripts/publish.py assemble --user NAME
  weights   upload the two trained models and their card      uv run python scripts/publish.py weights --user NAME
  space     build the page's folder and upload it             uv run python scripts/publish.py space --user NAME

Run scripts/make_examples.py first: the page opens on its results.
"""
import argparse
import shutil
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "badminton-rally-analyzer"
WEIGHTS = ("tracknet_best.pt", "shot_video_best.pt")
NOT_ON_THE_PAGE = {"yt-dlp", "gradio"}  # downloading training videos; set by sdk_version in space/README.md
MADE_BY = ".made_by_publish_py"


def requirements() -> str:
    """The project's packages at the versions in uv.lock, so a rebuild of the page can't change them.

    Without ``spaces``: Hugging Face installs its own version, and asking for another one stops the build."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    version = {p["name"]: p["version"].split("+")[0] for p in lock["package"]}  # without "+cu128", a build for this laptop
    names = [dep.split(">=")[0].strip() for dep in project["dependencies"]]
    return "\n".join(f"{n}=={version[n]}" for n in names if n not in NOT_ON_THE_PAGE) + "\n"


def model_card() -> str:
    return (ROOT / "docs" / "model_card.md").read_text(encoding="utf-8")


def assemble(user: str, out: Path, examples: Path) -> Path:
    """The page's folder: its own files, the package (with its small hit model), the configs and the examples. The two
    big models are not in it: the page downloads them when it starts."""
    out = Path(out)
    if out.exists():
        if any(out.iterdir()) and not (out / MADE_BY).exists():
            raise SystemExit(f"{out} is not a folder made by this script; choose another --out")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MADE_BY).touch()
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src" / "badminton_analyzer", out / "badminton_analyzer", ignore=skip)
    shutil.copytree(examples, out / "examples", ignore=skip)
    (out / "configs").mkdir()
    shutil.copyfile(ROOT / "configs" / "pipeline.yaml", out / "configs" / "pipeline.yaml")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    for name in ("app.py", "shared_gpu.py"):
        shutil.copyfile(ROOT / "space" / name, out / name)
    (out / "README.md").write_text((ROOT / "space" / "README.md").read_text(encoding="utf-8").replace("{user}", user),
                                   encoding="utf-8")
    (out / "requirements.txt").write_text(requirements(), encoding="utf-8")
    return out


def upload_weights(user: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    repo = f"{user}/{NAME}"
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=model_card().encode("utf-8"), path_in_repo="README.md", repo_id=repo)
    for name in WEIGHTS:
        api.upload_file(path_or_fileobj=ROOT / "models" / name, path_in_repo=name, repo_id=repo)
    return f"https://huggingface.co/{repo}"


def upload_space(user: str, folder: Path) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    repo = f"{user}/{NAME}"
    api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder, ignore_patterns=[MADE_BY],
                      delete_patterns=["badminton_analyzer/*", "examples/*"])  # files since removed here go there too
    return f"https://huggingface.co/spaces/{repo}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("assemble", "weights", "space"))
    parser.add_argument("--user", required=True, help="Hugging Face account name")
    parser.add_argument("--examples", type=Path, default=ROOT / "outputs" / "space" / "examples")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "space" / "page")
    args = parser.parse_args()
    if args.command == "weights":
        print(upload_weights(args.user))
        return 0
    folder = assemble(args.user, args.out, args.examples)
    print(upload_space(args.user, folder) if args.command == "space" else folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
