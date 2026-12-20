"""Precision context shared by online tracking and grounding."""

from contextlib import contextmanager, nullcontext

import torch


@contextmanager
def tracking_inference(*, synchronize: bool = False):
    """Use the same precision for step tracking, grounding and split rendering."""
    cuda = torch.cuda.is_available()
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext():
            yield
        if synchronize and cuda:
            torch.cuda.current_stream().synchronize()


@contextmanager
def monitor_inference(runtime):
    """Keep fast-agent kernels off the SAM2 stream. Wait for model initialization once."""
    if not torch.cuda.is_available():
        yield
        return
    if runtime.monitor_stream is None:
        runtime.monitor_stream = torch.cuda.Stream()
        runtime.monitor_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(runtime.monitor_stream):
        yield
