"""Offline pattern-switch check on a LeRobot dataset.

Replays the stage classifier and the router stabilizer at a chosen rate, with the
training-aligned 12x28 proprio window. It does not load SAM2 or Qwen.

    python -m scripts.eval_pattern_monitor \
        --dataset-root /mnt/hzx/data/lerobot/Zzming/piper_classify/classify_v3 \
        --config configs/inference/local/classify_slow_qwen_fast_router_local.yaml \
        --sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hint.agents.fast.router.data.dataset import LeRobotPaths  # noqa: E402
from hint.agents.fast.router.runtime.manipulation_pattern_router import (  # noqa: E402
    ManipulationPatternRouter,
)
from hint.agents.fast.monitor.router_monitor import build_stage_predictor  # noqa: E402
from hint.core.config_loader import load_reasoning_config  # noqa: E402
from hint.core.routing import StageClassifierOutput  # noqa: E402


CAMERAS = ("global", "left_wrist", "right_wrist")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default="/mnt/hzx/data/lerobot/Zzming/piper_classify/classify_v3",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/inference/local/classify_slow_qwen_fast_router_local.yaml"),
    )
    parser.add_argument("--pattern-hz", type=float, default=15.0)
    parser.add_argument("--confirm-frames", type=int, default=3)
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = all episodes.")
    parser.add_argument("--tolerance-s", type=float, default=0.3)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "outputs/pattern_monitor_eval.json"))
    return parser.parse_args()


def _window(low: np.ndarray, index: int, length: int = 12) -> np.ndarray:
    start = index - length + 1
    if start >= 0:
        return low[start:index + 1]
    pad = np.repeat(low[:1], -start, axis=0)
    return np.concatenate([pad, low[:index + 1]], axis=0)


def _load_episode_frames(paths: LeRobotPaths, episode: int, limit: int) -> list[dict[str, Image.Image]]:
    captures = {}
    for camera in CAMERAS:
        path = paths.video_file_path(f"images.{camera}", episode)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        captures[camera] = cap
    frames: list[dict[str, Image.Image]] = []
    for _ in range(limit):
        decoded = {}
        ok = True
        for camera, cap in captures.items():
            success, bgr = cap.read()
            if not success:
                ok = False
                break
            small = cv2.resize(bgr, (160, 120), interpolation=cv2.INTER_AREA)
            decoded[camera] = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if not ok:
            break
        frames.append(decoded)
    for cap in captures.values():
        cap.release()
    return frames


def _changes(stages: list[tuple[int, int]]) -> list[tuple[int, int]]:
    changes = []
    previous = None
    for frame, stage in stages:
        if previous is not None and stage != previous:
            changes.append((frame, stage))
        previous = stage
    return changes


def _score(
    detected: list[tuple[int, int]],
    truth: list[tuple[int, int]],
    *,
    tolerance: int,
    num_frames: int,
    pred_ids: list[int],
    gt_ids: list[int],
) -> dict:
    used = set()
    matched = []
    for frame, stage in detected:
        for index, (gt_frame, gt_stage) in enumerate(truth):
            if index in used or gt_stage != stage:
                continue
            if abs(frame - gt_frame) <= tolerance:
                used.add(index)
                matched.append(frame - gt_frame)
                break
    accuracy = float(np.mean([int(p == g) for p, g in zip(pred_ids, gt_ids)])) if pred_ids else 0.0
    return {
        "frames": num_frames,
        "accuracy": accuracy,
        "detected": len(detected),
        "gt_changes": len(truth),
        "matched": len(matched),
        "false_switches": len(detected) - len(matched),
        "missed": len(truth) - len(matched),
        "mean_latency_frames": float(np.mean(matched)) if matched else None,
    }


def _replay(predictor, router, frames, low, gt, stride: int, confirm: int, use_window: bool) -> dict:
    predictor.reset()
    router.reset()
    committed = None
    candidate = None
    count = 0
    detected = []
    pred_ids = []
    gt_ids = []
    for index in range(0, len(frames), stride):
        window = _window(low, index) if use_window else None
        prediction = predictor.predict(frames[index], low[index], low_dim_window=window)
        decision = router.decide(
            StageClassifierOutput.from_payload(
                prediction.to_payload(),
                default_stage=router.registry.default_stage_name,
                default_stage_id=router.registry.default_stage_id,
            )
        )
        stage = int(decision.stage_id)
        pred_ids.append(stage)
        gt_ids.append(int(gt[index]))
        if committed is None:
            committed = stage
            continue
        if stage == committed:
            candidate = None
            count = 0
            continue
        count = count + 1 if stage == candidate else 1
        candidate = stage
        if count >= confirm:
            detected.append((index, stage))
            committed = stage
            candidate = None
            count = 0
    truth = _changes([(i, int(gt[i])) for i in range(0, len(frames), stride)])
    return _score(
        detected, truth, tolerance=max(stride, 9), num_frames=len(pred_ids),
        pred_ids=pred_ids, gt_ids=gt_ids,
    )


def main() -> None:
    args = parse_args()
    config = load_reasoning_config(args.config)
    predictor = build_stage_predictor(config)
    if predictor is None:
        raise SystemExit("config has no stage predictor checkpoint")
    router = ManipulationPatternRouter(config)
    paths = LeRobotPaths.from_root(args.dataset_root)
    fps = float(paths.fps)
    episodes = sorted(int(row["episode_index"]) for row in pd.read_json(
        Path(args.dataset_root) / "meta" / "episodes.jsonl", lines=True
    ).to_dict(orient="records"))
    if args.max_episodes > 0:
        episodes = episodes[:args.max_episodes]
    if args.sweep:
        settings = [
            ("hz10_c1", 10.0, 1, True),
            ("hz15_c1", 15.0, 1, True),
            ("hz15_c3", 15.0, 3, True),
            ("hz30_c3", 30.0, 3, True),
            ("sparse3_no_window", 3.0, 1, False),
        ]
    else:
        settings = [("custom", args.pattern_hz, args.confirm_frames, True)]
    totals = {name: [] for name, *_ in settings}
    for episode in episodes:
        table = pd.read_parquet(
            paths.parquet_path(episode), columns=["state", "effort", "stage_id_gt"],
        )
        states = np.stack(table["state"].to_numpy()).astype(np.float32)
        efforts = np.stack(table["effort"].to_numpy()).astype(np.float32)
        low = np.concatenate([states, efforts], axis=1)
        gt = table["stage_id_gt"].to_numpy().astype(int)
        frames = _load_episode_frames(paths, episode, len(table))
        limit = min(len(frames), len(low))
        print(f"[episode {episode}] {limit} frames", flush=True)
        for name, hz, confirm, use_window in settings:
            stride = max(1, int(round(fps / hz)))
            score = _replay(
                predictor, router, frames[:limit], low[:limit], gt[:limit],
                stride, confirm, use_window,
            )
            totals[name].append(score)
            print(
                f"  {name}: acc={score['accuracy']:.3f} "
                f"false={score['false_switches']} missed={score['missed']} "
                f"latency={score['mean_latency_frames']}",
                flush=True,
            )
        del frames
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary = {}
    for name, rows in totals.items():
        summary[name] = {
            "episodes": len(rows),
            "accuracy": float(np.mean([row["accuracy"] for row in rows])) if rows else None,
            "false_switches": int(sum(row["false_switches"] for row in rows)),
            "missed": int(sum(row["missed"] for row in rows)),
            "matched": int(sum(row["matched"] for row in rows)),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "episodes": totals}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
