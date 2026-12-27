"""Turns the shared GPU's errors into messages for the visitor."""
import functools
from collections.abc import Callable

import gradio as gr
from spaces.zero import ZeroGPUException, ZeroGPUTaskException


def explain_errors(gpu_fn: Callable) -> Callable:
    """``gpu_fn``, a function run by ``spaces.GPU``, with errors a visitor can act on."""
    @functools.wraps(gpu_fn)
    def run(*args):
        try:
            return gpu_fn(*args)
        except ZeroGPUTaskException as exc:  # our own error; the library's text for it is only its type
            raise exc.exception from exc
        except ZeroGPUException as exc:  # no GPU: used-up time, a long queue, a stopped run
            raise gr.Error(f"{str(exc).rstrip('.')}. The finished examples still work.", title="The shared GPU can't run this now",
                           print_exception=False) from exc
    return run
