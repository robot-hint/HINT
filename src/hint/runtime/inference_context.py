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
            torch.cuda.synchronize()

