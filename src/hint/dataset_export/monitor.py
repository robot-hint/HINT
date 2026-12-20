"""Export Fast-selected camera segments and instructions at the recording frame rate."""
from __future__ import annotations

from dataclasses import replace
from itertools import islice
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hint.agents.fast.router.data.dataset import LeRobotPaths
from hint.agents.fast.tracking.sam2_video_tracker import Sam2VideoSegmentTracker
from hint.core.routing import ALL_CAMERAS
from hint.dataset_export.attention_bbox import (
    masks_to_patch_attention_maps, semantic_grounding_columns,
    update_info_semantic_grounding_features, write_semantic_grounding_parquet,
)
from hint.dataset_export.lerobot_metadata import (
    compute_video_image_stats, update_info_video_metadata, validate_common_dataset_files,
)
from hint.dataset_export.preprocessing.prepare_dataset import write_rendered_video_stream
from hint.dataset_export.tools.annotate_prompt_to_lerobot import (
    FrameTaskWriter, carry_forward_instructions, frame_instruction_sidecar_path,
    write_frame_instruction_sidecar,
)
from hint.interface.attention import resize_policy_image, resolve_model_input_resolution, resolve_output_resolution
from hint.interface.highlighting import MaskRenderConfig, mask_to_pil, render_mask_overlay
from hint.tasks.spec import online_task_spec


def segments(record):
    """Hold each observed route forward. Never carry a mask over a loss or completion."""
    rows = record["rows"]
    stop = record["stop_frame"]
    if stop == rows[-1]["frame"]:
        stop = record["length"]
    start = None
    previous = None
    for j, row in enumerate(rows):
        key = (row["action"], row["camera"]) if row["valid"] else None
        if previous != key or row["calls"]:
            if start is not None:
                yield start, row["frame"]
            start = j if key else None
        previous = key
    if start is not None:
        yield start, stop


def render_episode(source, dest, episode, idx, folder, record, config, tracker):
    n = record["length"]
    rows = record["rows"]
    spec = online_task_spec(config["task"]["name"])
    render = MaskRenderConfig.from_config(config)
    size = resolve_output_resolution(config)
    with np.load(folder / "masks.npz") as arrays:
        seeds = arrays["masks"]
    tracked = {cam: {} for cam in ALL_CAMERAS}
    sizes = {}
    stats = {}
    for cam in ALL_CAMERAS:
        key = config["cameras"][cam]
        with av.open(str(source.video_file_path(key, episode))) as video:
            frames = [f.to_image() for f in islice(video.decode(video=0), n)]
        if len(frames) != n:
            raise ValueError(f"{key} has {len(frames)} frames, expected {n}")
        sizes[cam] = frames[0].size
        masks = tracked[cam]
        for j, end in segments(record):
            row = rows[j]
            if row["camera"] != cam:
                continue
            start = row["frame"]
            stage = "transport_contact" if row["action"] % 2 else "free_move"
            mode = spec.resolve_segment_render_mode(None, camera=cam, stage_name=stage)
            print(episode, cam, start, end, row["instruction"], flush=True)
            if mode == "area_placement":
                fixed = np.asarray(mask_to_pil(seeds[j], sizes[cam])) > 0
                masks.update(dict.fromkeys(range(start, end), fixed))
            else:
                local = tracker.track_segment(frames[start:end], initial_mask=seeds[j].astype(bool))
                masks.update({start + i: m for i, m in local.items()})
        for i, image in enumerate(frames):
            if i in masks:
                image = render_mask_overlay(image, masks[i], render)
            frames[i] = resize_policy_image(image, size)
        path = dest.video_file_path(key, idx)
        write_rendered_video_stream(path, frames, fps=source.fps)
        stats[key] = compute_video_image_stats(path)
    resolution = resolve_model_input_resolution(config)
    maps = masks_to_patch_attention_maps(tracked_masks=tracked, image_sizes=sizes,
                                        frame_count=n, model_input_resolution=resolution)
    write_semantic_grounding_parquet(dest.parquet_path(idx), maps_by_camera=maps,
                                    columns=semantic_grounding_columns(config), model_input_resolution=resolution)
    return stats


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def column_stats(values):
    x = np.asarray(values)
    if x.ndim == 1:
        x = x[:, None]
    stats = {k: getattr(x, k)(axis=0).tolist() for k in ("min", "max", "mean", "std")}
    stats["count"] = [len(x)]
    return stats


def export_dataset(dataset: Path, episodes, replay_root: Path, output: Path, config):
    source = LeRobotPaths.from_root(dataset)
    dest = replace(source, root=output)
    meta = output / "meta"
    output.mkdir(exist_ok=False, parents=True)
    meta.mkdir()
    info = json.loads((dataset / "meta/info.json").read_text())
    tracker = Sam2VideoSegmentTracker(config)
    episode_rows, stats = [], []
    total = 0
    for idx, episode in enumerate(episodes):
        folder = replay_root / str(episode)
        record = json.loads((folder / "replay.json").read_text())
        table = pq.read_table(source.parquet_path(episode), columns=[
            key for key, feature in info["features"].items() if feature["dtype"] != "video"
        ])
        n = len(table)
        if n != record["length"] or record["fps"] != source.fps:
            raise ValueError(f"Recording and replay differ for episode {episode}")
        for key, values in (("index", np.arange(total, total + n)), ("episode_index", np.full(n, idx))):
            table = table.set_column(table.schema.get_field_index(key), key, pa.array(values))
        path = dest.parquet_path(idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        instructions = [""] * n
        for row in record["rows"]:
            instructions[row["frame"]] = row["instruction"]
        # Once the last release is confirmed the live policy falls back to
        # the episode prompt. Do not extend the last Place over the idle tail.
        stop = record["stop_frame"]
        if (record.get("plan") and record["completions"] == 2 * len(record["plan"])
                and record["rows"][-1]["frame"] < stop < n):
            instructions[stop] = online_task_spec(config["task"]["name"]).instruction
        write_frame_instruction_sidecar(frame_instruction_sidecar_path(output, path.stem),
                                        carry_forward_instructions(instructions))
        video_stats = render_episode(source, dest, episode, idx, folder, record, config, tracker)
        stats.append(dict(episode_index=idx, stats=video_stats))
        episode_rows.append(dict(episode_index=idx, tasks=[], length=n))
        total += n

    count = len(episodes)
    info.update(total_episodes=count, total_frames=total, total_videos=count * len(ALL_CAMERAS),
                total_chunks=dest.episode_chunk(count - 1) + 1, splits={"train": f"0:{count}"})
    (meta / "info.json").write_text(json.dumps(info, indent=2))
    write_jsonl(meta / "episodes.jsonl", episode_rows)
    FrameTaskWriter(output).write()
    update_info_video_metadata(output, list(config["cameras"].values()))
    update_info_semantic_grounding_features(output, columns=semantic_grounding_columns(config),
                                            model_input_resolution=resolve_model_input_resolution(config))
    for idx, item in enumerate(stats):
        table = pq.read_table(dest.parquet_path(idx))
        for key in table.column_names:
            item["stats"][key] = column_stats(table[key].to_pylist())
    write_jsonl(meta / "episodes_stats.jsonl", stats)
    validate_common_dataset_files(output)
    print(f"Exported {count} episodes, {total} frames to {output}")
