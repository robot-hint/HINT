"""Prepare a snapshot, run the monitor without decision_lock, then publish."""
import time

from hint.agents.fast.monitor.types import MonitorInput
from hint.runtime.inference_context import monitor_inference
from . import stage, subtask


def strategy(runtime):
    return subtask if runtime.router is None else stage


def commit_monitor(runtime, prep, *, stage_payload=None, stage_id=None, low_dim=None,
                   low_dim_window=None, task_instruction=None):
    args = dict(stage_id=stage_id, stage_payload=stage_payload, low_dim=low_dim,
                low_dim_window=low_dim_window, task_instruction=task_instruction)
    with runtime.decision_lock:
        flow = strategy(runtime)
        sample = flow.prepare(runtime, prep, **args)
        if sample is not None and not isinstance(sample, MonitorInput):
            return sample  # Review or explicit failure already published.

    prediction = monitor_ms = None
    if sample is not None:
        started = time.perf_counter()
        with monitor_inference(runtime):
            prediction = runtime.fast_agent.monitor.update(sample)
        monitor_ms = (time.perf_counter() - started) * 1000
        args["stage_id"] = prediction.stage_id

    with runtime.decision_lock:
        if flow is subtask or runtime.slow_agent.joint:
            return flow.commit(runtime, prep, prediction, monitor_ms, **args)
    # Legacy stage commits can call slow models. Lock only for publication.
    return flow.commit(runtime, prep, prediction, monitor_ms, **args)
