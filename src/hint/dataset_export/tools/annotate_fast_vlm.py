"""Generate separate six-stage proposals for recorded Piper pick/place episodes."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hint.agents.fast.router.annotation import FAST_STAGE_COLUMN
from hint.agents.fast.monitor.types import MonitorInput
from hint.agents.fast.monitor.vlm_monitor import VLMMonitor
from hint.agents.fast.router.data.dataset import LOW_HISTORY, LeRobotPaths
from hint.core.contracts import Event
from hint.core.config_loader import PROJECT_ROOT, deep_merge_mappings, load_reasoning_config
from hint.core.routing import ALL_CAMERAS, GLOBAL_CAMERA, LEFT_WRIST_CAMERA, RIGHT_WRIST_CAMERA
from hint.dataset_export.preprocessing.dataset_utils import (
    expand_per_gpu_worker_assignments,
    parse_physical_gpu_ids,
)


# Use the annotation schema, independent of task-specific camera overrides at render time.
STAGES = {
    GLOBAL_CAMERA: (1, 6),
    LEFT_WRIST_CAMERA: (2, 4),
    RIGHT_WRIST_CAMERA: (3, 5),
}
INSTRUCTIONS = ("pick up the next object", "place the object at the target")


def expand_stages(ticks, length, confirmation_frames):
    """Estimate transition times by compensating for the confirmation window offline."""
    frames, labels = map(np.asarray, zip(*ticks))
    start = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    boundaries = frames[np.maximum(0, start - confirmation_frames + 1)]
    return np.repeat(labels[start], np.diff(np.r_[boundaries, length])).astype(np.int8)


def annotate_episode(monitor, paths, cameras, episode, stride):
    sensors = pq.read_table(paths.parquet_path(episode), columns=["state", "effort"])
    low = np.concatenate([np.stack(sensors[key].to_numpy()) for key in ("state", "effort")], axis=1)
    padded = np.pad(low, ((LOW_HISTORY - 1, 0), (0, 0)), mode="edge")
    monitor.reset()
    cursor = 0
    ticks = []
    with ExitStack() as stack:
        videos = [stack.enter_context(av.open(str(paths.video_file_path(cameras[c], episode)))) for c in ALL_CAMERAS]
        streams = zip(*(video.decode(video=0) for video in videos))
        for i in range(len(low)):
            frames = next(streams, None)
            if frames is None:
                raise ValueError(f"Episode {episode} has incomplete video at frame {i}")
            if i % stride:
                continue
            placing = bool(cursor % 2)
            result = monitor.update(MonitorInput(
                images={name: frame.to_image() for name, frame in zip(ALL_CAMERAS, frames)},
                robot_state=low[i, :14], low_dim_window=padded[i:i + LOW_HISTORY],
                instruction=INSTRUCTIONS[placing], placing=placing, subtask_index=cursor // 2, now=i / paths.fps,
            ))
            if result.complete:
                cursor += 1
            elif placing and result.event == Event.EXECUTION_FAILED:
                cursor -= 1
            camera = GLOBAL_CAMERA if result.complete else result.camera
            ticks.append((i, STAGES[camera][cursor % 2]))
    return ticks, cursor, len(low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Task data preset")
    parser.add_argument("--src-root", type=Path, required=True)
    parser.add_argument("--dst-root", type=Path, required=True, help="New directory for stage proposals")
    parser.add_argument("--stride", type=int, default=10, help="Monitor every N frames (10 gives 3 Hz at 30 fps)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpu-ids", help="Comma-separated physical GPUs. Omit to use the current environment.")
    parser.add_argument("--num-workers", type=int, default=1, help="Monitor processes per GPU")
    args = parser.parse_args()
    paths = LeRobotPaths.from_root(args.src_root)
    defaults = load_reasoning_config(PROJECT_ROOT / "configs/agent/fast/vlm/inference.yaml")
    config = deep_merge_mappings(defaults, load_reasoning_config(args.config))
    fast = config["agents"]["fast"]
    if fast["subtask_type"] != "pick_place" or fast["model"]["backend"] != "local":
        parser.error("Stage proposals require a local pick/place monitor")
    if paths.fps != fast["robot"]["window_fps"]:
        parser.error("Match agents.fast.robot.window_fps to the recording frame rate")
    if not 0 < args.stride <= paths.fps * fast["max_gap_sec"]:
        parser.error("Choose a positive stride within the monitor's maximum observation gap")
    episodes = (paths.root / "meta/episodes.jsonl").read_text().splitlines()[:args.limit]
    devices = [None]
    if args.gpu_ids is not None:
        devices = expand_per_gpu_worker_assignments(parse_physical_gpu_ids(args.gpu_ids), args.num_workers)
        devices = devices[:len(episodes)]
    elif args.num_workers != 1:
        parser.error("--num-workers requires --gpu-ids")
    if not episodes:
        parser.error("No episodes selected")
    args.dst_root.mkdir(parents=True, exist_ok=False)
    worker_args = (devices, config, paths, episodes, args.stride, args.dst_root)
    if len(devices) == 1:
        annotate_shard(0, *worker_args)
    else:
        from torch.multiprocessing import spawn

        spawn(annotate_shard, args=worker_args, nprocs=len(devices))


def annotate_shard(rank, devices, config, paths, episodes, stride, dst_root):
    # Restrict model auto-placement before loading Qwen. Each episode has one writer.
    if devices[rank] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(devices[rank])
    episodes = episodes[rank::len(devices)]
    fast = config["agents"]["fast"]
    monitor = VLMMonitor(config)
    for line in episodes:
        episode = json.loads(line)["episode_index"]
        ticks, count, length = annotate_episode(monitor, paths, config["cameras"], episode, stride)
        labels = expand_stages(ticks, length, fast["stability_frames"])
        target = dst_root / f"episode_{episode:06d}.parquet"
        pq.write_table(pa.table({FAST_STAGE_COLUMN: labels}), target)
        print(f"{target} frames={length} completed_actions={count}", flush=True)


if __name__ == "__main__":
    main()
