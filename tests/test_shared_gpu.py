"""The public page's messages when the shared GPU fails, using the error types Hugging Face's library really raises."""
import importlib.util
from pathlib import Path

import gradio as gr
import pytest
from spaces.zero import ZeroGPUQuotaExceeded, ZeroGPUTaskAborted, ZeroGPUTaskException

from badminton_analyzer.app import analyze
from tests.helpers import CLICKS_160, CONFIG, make_video

spec = importlib.util.spec_from_file_location("shared_gpu", Path(__file__).parents[1] / "space" / "shared_gpu.py")
shared_gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared_gpu)


def analyze_with(error, tmp_path):
    def gpu_detect(video_path, points, config_path):
        raise error

    return analyze(str(make_video(tmp_path / "v.mp4")), CLICKS_160, str(CONFIG), tmp_path, shared_gpu.explain_errors(gpu_detect))


@pytest.mark.parametrize("error", [
    ZeroGPUQuotaExceeded("You have exceeded your free ZeroGPU quota (65s requested vs. 12s left). Try again in 3:10:00"),
    ZeroGPUTaskAborted("GPU task aborted while waiting for `detect` task"),
])
def test_a_visitor_without_gpu_time_gets_a_proper_message(error, tmp_path):
    with pytest.raises(gr.Error) as shown:
        analyze_with(error, tmp_path)
    assert str(error) in shown.value.message and "examples" in shown.value.message


def test_our_own_errors_keep_their_words_when_they_come_from_the_gpu_process(tmp_path):
    # The library's own text for these is only the error's type, such as "ValueError".
    error = ZeroGPUTaskException("ValueError", ValueError("the video ended early"), "traceback")
    assert analyze_with(error, tmp_path)[3] == "Error: the video ended early"
