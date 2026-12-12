"""Causal Astra and Fast VLM replay. Only --online can send selected frames to the Responses API.

The runtime sees raw images, the original goal and a trailing state window.
Labels and rendered videos are loaded only by the scorer after replay.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import getpass
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from eval_vlm_router import LeRobotPaths, ROOT, STAGE_CAMERA, _frames, _window, peg_plan, references
from hint.core.routing import MultiCameraFrame
from hint.core.config_loader import load_reasoning_config
from hint.dataset_export.task_context import DatasetTaskContextProvider
from hint.runtime import pipeline, session_state
from hint.tools.vlm.backend import OnlineVLMError, build_vlm


class RecordedModel:
    """Store only model replies, keyed by the exact input. A cache miss never sends data by default."""

    def __init__(self, folder, settings, online):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.settings = settings
        self.client = build_vlm(settings) if online else None
        self.calls = []
        self.frame = 0

    def generate(self, images, prompt, *, max_new_tokens):
        signature = json.dumps([self.settings, max_new_tokens, images[0].size, prompt], sort_keys=True)
        key = hashlib.sha256(signature.encode() + images[0].tobytes()).hexdigest()
        path = self.folder / f"{key}.json"
        if not path.exists():
            if self.client is None:
                raise RuntimeError(f"No cached response for frame {self.frame}")
            start = time.monotonic()
            try:
                raw = self.client.generate(images, prompt, max_new_tokens=max_new_tokens)
            except OnlineVLMError:
                raw = None
            path.write_text(json.dumps(dict(raw=raw, seconds=time.monotonic() - start)))
        reply = json.loads(path.read_text())
        failed = reply["raw"] is None
        self.calls.append(dict(frame=self.frame, key=key, seconds=reply["seconds"], failed=failed))
        if failed:
            raise OnlineVLMError(f"Request failed at frame {self.frame}")
        print(self.frame, reply["raw"][:190], flush=True)
        return reply["raw"]


def replay(args, runtime, episode):
    paths = LeRobotPaths.from_root(args.dataset)
    folder = args.out / str(episode)
    records = RecordedModel(folder / "responses", runtime.config["agents"]["slow"]["model"], args.online)
    states = pd.read_parquet(paths.parquet_path(episode), columns=["state", "effort"])
    low = np.concatenate([np.stack(states["state"]), np.stack(states["effort"])], axis=1)
    context = args.contexts.resolve(episode_index=episode, episode_name=f"episode_{episode:06d}")
    frames = _frames(paths, episode, args.stride)
    first = next(frames)
    slow = runtime.slow_agent
    slow.model = records
    state = slow.initialize(image=first[1]["global"], dino_client=None, task_context=context)
    plan = list(zip(state.target_labels, state.target_placements))
    session_state.clear_task_state()
    session_state.set_task_state(state)
    runtime.reset_for_task_if_needed(state)
    monitor = runtime.fast_agent.monitor
    update = monitor.update
    rows, masks, maps = [], [], []

    # Use the recording clock so API/GPU latency cannot alter gripper debounce.
    with patch.object(monitor, "update", lambda sample: update(replace(sample, now=i / paths.fps))), \
         patch.object(pipeline, "_save_stage_outputs"):
        for i, images in chain([first], frames):
            if i >= len(low):
                break
            records.frame = i
            count = len(records.calls)
            result = pipeline.run_stage_aware_frame_pipeline(
                frames=MultiCameraFrame(images), robot_state=low[i, :14],
                low_dim_window=_window(low, i), config_path=args.config,
            )
            if not result.output_cameras:
                break
            camera = result.output_cameras[0]
            track = runtime.tracker_manager.states[camera]
            mask = track.mask if track.valid else np.zeros((1, 1), bool)
            masks.append(cv2.resize(mask.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST))
            maps.append(result.semantic_grounding[camera]["attention_map"])
            rows.append(dict(frame=i, camera=camera, event=result.metadata["event"],
                             action=state.progress_idx * 2 + int(runtime.subtask_manager.placing),
                             instruction=result.instruction, progress=result.decision.progress,
                             calls=len(records.calls) - count, valid=track.valid,
                             source=track.metadata.get("grounding_source")))
    np.savez_compressed(folder / "masks.npz", masks=np.asarray(masks), maps=np.asarray(maps, dtype=np.float32))
    result = dict(rows=rows, calls=records.calls, plan=plan,
                  completions=state.progress_idx * 2 + int(runtime.subtask_manager.placing),
                  stop_frame=i, length=len(low), fps=paths.fps, stride=args.stride)
    (folder / "replay.json").write_text(json.dumps(result, indent=2))
    print(episode, len(rows), "frames,", result["completions"], "actions", flush=True)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def overlay_mask(raw, rendered):
    """Estimate the silhouette from paired 224px videos, including the white outline."""
    before = raw.astype(np.float32)
    after = rendered.astype(np.float32)
    fill = .68 * before + .32 * np.array([0, 220, 120], np.float32)
    change = np.linalg.norm(after - before, axis=2)
    error = np.minimum(np.linalg.norm(after - fill, axis=2), np.linalg.norm(after - 255, axis=2))
    marked = ((change > 20) & (error < change)).astype(np.uint8)
    # The original 3px outline extends about one pixel outside the resized mask.
    kernel = np.ones((3, 3), np.uint8)
    return cv2.erode(cv2.morphologyEx(marked, cv2.MORPH_CLOSE, kernel), kernel).astype(bool)


def place_mask_scores(episode, raw, rendered, masks, by_frame, scores):
    import av

    targets = {s["frame"]: s for s in scores if s["phase"] == "place" and s["grid_iou"] is not None}
    with av.open(str(raw.video_file_path("images.global", episode))) as a, \
         av.open(str(rendered.video_file_path("images.global", episode))) as b:
        for i, (x, y) in enumerate(zip(a.decode(video=0), b.decode(video=0))):
            if i not in targets:
                continue
            truth = overlay_mask(x.to_ndarray(format="rgb24"), y.to_ndarray(format="rgb24"))
            row = targets[i]
            pred = masks[by_frame[i]].astype(bool) if row["camera_match"] else np.zeros_like(truth)
            row["estimated_place_mask_iou"] = (pred & truth).sum() / max(1, (pred | truth).sum())


def score(args, episode):
    folder = args.out / str(episode)
    record = json.loads((folder / "replay.json").read_text())
    rows = record["rows"]
    by_frame = {r["frame"]: j for j, r in enumerate(rows)}
    with np.load(folder / "masks.npz") as arrays:
        maps, masks = arrays["maps"], arrays["masks"]
    suffix = {"classify": "_subtask", "letter": "_224_both", "peg_in_hole": "_both"}[args.task]
    rendered = LeRobotPaths.from_root(Path(f"{args.dataset}{suffix}"))
    frame = pd.read_parquet(rendered.parquet_path(episode))
    stages = frame.stage_id_gt.to_numpy()
    if args.task == "peg_in_hole":
        # A close-up after transport is still placement until the arm returns
        # to free motion, even when labelled as a grasp in the raw recording.
        phase = stages.copy()
        placing = False
        for i, stage in enumerate(stages):
            if stage == 1:
                placing = False
            elif stage in (4, 5, 6):
                placing = True
            if placing:
                phase[i] = 6
        refs = references(phase)
        goal = next(r["tasks"][0] for r in read_rows(rendered.root / "meta/episodes.jsonl")
                    if r["episode_index"] == episode)
        plan = peg_plan(goal)
        instructions = [plan[action] for action, _ in refs]
    else:
        refs = references(stages)
        raw = LeRobotPaths.from_root(Path(f"{args.dataset}_subtask_raw"))
        tasks = {r["task_index"]: r["task"] for r in read_rows(raw.root / "meta/tasks.jsonl")}
        instructions = pd.read_parquet(raw.parquet_path(episode), columns=["task_index"]).task_index.map(tasks)
    changes = {}
    for r in rows:
        changes.setdefault(r["action"], r)
    expected = {}
    scores = []
    stride = record.get("stride", args.stride)
    for i, (action, progress) in enumerate(refs):
        expected.setdefault(action, i)
        if i % stride:
            continue
        cam = STAGE_CAMERA[stages[i]]
        j = by_frame.get(i)
        row = rows[j] if j is not None else {}
        truth = np.stack(frame[cam + "_semantic_grounding"][i]) > 0
        same_cam = row.get("camera") == cam
        same_instruction = row.get("instruction") == instructions[i]
        pred = (maps[j] > 0) if same_cam else np.zeros_like(truth)
        iou = (truth & pred).sum() / (truth | pred).sum() if truth.any() else None
        scores.append(dict(frame=i, action=action, camera=cam, instruction=instructions[i],
                           phase="place" if action % 2 else "pick" if cam == "global" else "wrist",
                           camera_match=same_cam, instruction_match=same_instruction,
                           progress_error=abs(row.get("progress", 0) - progress), grid_iou=iou,
                           matched_iou=iou if same_cam and same_instruction else None))
    correct = sum(changes.get(k, {}).get("instruction") == instructions[i] for k, i in expected.items())
    expected[len(expected)] = len(refs)
    predicted = {k: v["frame"] for k, v in changes.items()}
    if record["completions"] > max(predicted, default=-1):
        predicted[record["completions"]] = record["stop_frame"]
    timing = [(predicted[k] - start) / record["fps"] for k, start in expected.items() if k and k in predicted]
    if args.task == "classify":
        place_mask_scores(episode, raw, rendered, masks, by_frame, scores)
    data = pd.DataFrame(scores)
    data.to_csv(folder / "frames.csv", index=False)
    stats = data.drop(columns=["frame", "action", "camera", "instruction", "phase"])
    summary = dict(
        episode=episode, frames=len(data), calls=len(record["calls"]),
        actions=len(expected) - 1, completed=record["completions"],
        correct=correct,
        within_half_second=sum(abs(t) <= .5 for t in timing),
        timing_seconds=np.round(timing, 3).tolist(), timing_mae=float(np.mean(np.abs(timing))) if timing else None,
        **stats.mean().to_dict(),
        phases=stats[["grid_iou", "matched_iou"]].groupby(data.phase).mean().to_dict(orient="index"),
    )
    # Missing reference masks for a whole phase are reported as null.
    summary = json.loads(json.dumps(summary), parse_constant=lambda _: None)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("classify", "letter", "peg_in_hole"), default="classify")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--export-only", action="store_true", help="Render a saved replay without any VLM calls")
    parser.add_argument("--export", type=Path, help="New LeRobot dataset directory at the original frame rate")
    args = parser.parse_args()
    source = {"classify": "classify_mixed", "letter": "piper_letter_v2_big_annotation_merged",
              "peg_in_hole": "peg_in_hole_v4"}[args.task]
    args.dataset = args.dataset or Path("/dataset/robot/real_world/piper/lerobot") / args.task / source
    args.config = args.config or ROOT / f"configs/inference/remote/{args.task}_slow_astra_fast_vlm_remote.yaml"
    if args.stride < 1:
        parser.error("--stride must be positive")
    if args.export and (args.score_only or args.export.exists()):
        parser.error("--export needs a new output directory and cannot be used with --score-only")
    if args.export_only and not args.export:
        parser.error("--export-only requires --export")
    if not (args.score_only or args.export_only):
        if args.online:
            os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
            if not os.getenv("OPENAI_API_KEY"):
                os.environ["OPENAI_API_KEY"] = getpass.getpass("API key (hidden): ")
        data_cfg = load_reasoning_config(ROOT / f"configs/data/{args.task}_slow_astra_fast_router.yaml")
        args.contexts = DatasetTaskContextProvider.from_config(data_cfg, args.dataset)
        os.environ["REASONING_AGENT_CONFIG"] = str(args.config)
        os.environ["REASONING_AGENT_RENDER_IMAGE_DIR"] = str(args.out / "live")
        runtime = pipeline.get_runtime()
        runtime.ensure_loaded(args.config)
        for ep in args.episodes:
            replay(args, runtime, ep)
    if args.export:
        from hint.dataset_export.monitor import export_dataset
        export_dataset(args.dataset, args.episodes, args.out, args.export, load_reasoning_config(args.config))
    if args.score_only or (args.task == "classify" and not args.export_only):
        for ep in args.episodes:
            score(args, ep)


if __name__ == "__main__":
    main()
