"""Replay sorting, spelling or peg-in-hole causally. Labels are only used for scoring.

Use --prompt visual, visibility, gripper, state or history to compare Qwen prompts.
Raw results score the two Qwen answers before the online state/temporal filter.
The trained baseline uses effort. The VLM uses it when use_force is enabled.
The checkpoint predicts stage-local progress, so compare its cameras only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import groupby
from pathlib import Path

import av
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hint.agents.fast.router.data.dataset import (  # noqa: E402
    LOW_HISTORY,
    LeRobotPaths,
)
from hint.agents.fast.monitor.types import MonitorInput  # noqa: E402
from hint.agents.fast.monitor.router_monitor import RouterMonitor  # noqa: E402
from hint.agents.fast.monitor.vlm_monitor import VLMMonitor  # noqa: E402
from hint.core.config_loader import load_reasoning_config  # noqa: E402
from hint.core.routing import ALL_CAMERAS  # noqa: E402

TASK_CONFIG = {
    "sorting": "classify",
    "spelling": "letter",
    "peg_in_hole": "peg_in_hole",
}

STAGE_CAMERA = {
    1: "global",
    2: "left_wrist",
    3: "right_wrist",
    4: "left_wrist",
    5: "right_wrist",
    6: "global",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_CONFIG), default="sorting")
    parser.add_argument("--dataset-root", help="Override the dataset path in the checkpoint config")
    parser.add_argument("--config", help="Override the task-specific VLM configuration")
    parser.add_argument(
        "--checkpoint",
        default="/data/checkpoints/finetuned/reasonvla/manipulation_pattern/joint_three_tasks/best.pt",
    )
    parser.add_argument("--episodes", help="Comma-separated episode IDs. Defaults to the checkpoint validation split.")
    parser.add_argument("--stride", type=int, default=5, help="Frame stride at 30 fps.")
    parser.add_argument("--plan-root", help="Override episode plan or spelling render summary directory")
    parser.add_argument("--prompt", choices=["state", "visual", "gripper", "visibility", "history"])
    parser.add_argument("--use-force", action=argparse.BooleanOptionalAction, default=None,
                        help="Override agents.fast.use_force (Piper effort feedback)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    if not args.config:
        filename = {
            "sorting": "classify_slow_qwen_fast_vlm_local.yaml",
            "spelling": "letter_slow_astra_fast_vlm_local.yaml",
        }.get(args.task)
        if filename is None:
            parser.error("peg-in-hole has no inference VLM preset; pass --config")
        args.config = str(ROOT / "configs/inference/local" / filename)
    if not args.out:
        stem = "pick_place" if args.task == "sorting" else args.task
        args.out = str(ROOT / "outputs" / f"{stem}_eval.json")
    return args


def _window(low: np.ndarray, index: int, length: int = LOW_HISTORY) -> np.ndarray:
    start = index - length + 1
    if start >= 0:
        return low[start : index + 1]
    pad = np.repeat(low[:1], -start, axis=0)
    return np.concatenate([pad, low[: index + 1]], axis=0)


def references(labels):
    """Merge approach and grasp before normalization. Exclude the idle tail."""
    placing = np.isin(labels, (4, 5, 6))
    if not placing.any():
        raise ValueError("No complete transfer in this episode")
    stop = int(np.flatnonzero(placing)[-1]) + 1
    boundaries = [0, *(np.flatnonzero(np.diff(placing[:stop])) + 1), stop]
    result = []
    for action, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        result.extend((action, float(p)) for p in np.linspace(0, 1, end - start))
    return result


def _frames(paths, episode, stride):
    from contextlib import ExitStack
    with ExitStack() as stack:
        videos = [stack.enter_context(av.open(str(paths.video_file_path(f"images.{name}", episode))))
                  for name in ALL_CAMERAS]
        for i, frames in enumerate(zip(*(video.decode(video=0) for video in videos))):
            if i % stride == 0:
                yield i, {name: frame.to_image() for name, frame in zip(ALL_CAMERAS, frames)}


def switch_metrics(rows, key, fps):
    """Match each transition once, within half a second of the same destination."""
    def changes(field):
        return [(b["episode"], b["frame"], b[field]) for a, b in zip(rows, rows[1:])
                if a["episode"] == b["episode"] and a[field] != b[field]]

    predicted = changes(key)
    expected = changes("gt_camera")
    deltas = []
    for episode, frame, camera in predicted:
        matches = [ref for ref in expected if ref[0] == episode and ref[2] == camera
                   and abs(frame - ref[1]) <= .5 * fps]
        if matches:
            ref = min(matches, key=lambda r: abs(frame - r[1]))
            expected.remove(ref)
            deltas.append(1000 * (frame - ref[1]) / fps)
    return {
        "switches": len(predicted),
        "unmatched_switches": len(predicted) - len(deltas),
        "missed_switches": len(expected),
        "switch_abs_error_ms": np.mean(np.abs(deltas)) if deltas else None,
        "switch_signed_delay_ms": np.mean(deltas) if deltas else None,
    }


def boundary_metrics(rows, fps, tolerance_s=.5):
    """Score route changes that can trigger grounding, without a live tracker.

    A new action and its initial view are one request. Count view-only changes
    separately. The initial reset and the final idle route have no next target.
    """
    def edges(episode, action, camera, last_action):
        for a, b in zip(episode, episode[1:]):
            if b[action] > last_action:
                continue
            if b[action] != a[action]:
                kind = "action"
            elif b[camera] != a[camera]:
                kind = "view"
            else:
                continue
            yield (kind, b[action], b[camera]), b["frame"]

    counts = {kind: {"predicted": 0, "reference": 0, "errors": []} for kind in ("action", "view")}
    for _, group in groupby(rows, key=lambda r: r["episode"]):
        episode = list(group)
        last = episode[-1]["gt_action"]
        expected = list(edges(episode, "gt_action", "gt_camera", last))
        for (kind, _, _), _frame in expected:
            counts[kind]["reference"] += 1
        for key, frame in edges(episode, "action", "monitor", last):
            stats = counts[key[0]]
            stats["predicted"] += 1
            match = min((item for item in expected if item[0] == key),
                        key=lambda item: abs(item[1] - frame), default=None)
            if match and abs(match[1] - frame) <= fps * tolerance_s:
                expected.remove(match)
                stats["errors"].append(1000 * (frame - match[1]) / fps)
    for stats in counts.values():
        errors = stats.pop("errors")
        hits = len(errors)
        stats.update(matched=hits, unmatched=stats["predicted"] - hits, missed=stats["reference"] - hits,
                     precision=hits / stats["predicted"] if stats["predicted"] else None,
                     recall=hits / stats["reference"] if stats["reference"] else None,
                     mae_ms=float(np.mean(np.abs(errors))) if errors else None,
                     signed_delay_ms=float(np.mean(errors)) if errors else None)
    return {"tolerance_ms": tolerance_s * 1000, **counts}


def summarize(rows, fps):
    latency = [r["ms"] for r in rows[1:]]
    wrist = [r for r in rows if r["gt_camera"] != "global"]
    stats = {
        "frames": len(rows), "wrist_frames": len(wrist),
        "generic_frames": sum(r["generic"] for r in rows),
        "action_accuracy": np.mean([r["action"] == r["gt_action"] for r in rows]),
        "route_boundaries": boundary_metrics(rows, fps),
        "first_ms": rows[0]["ms"],
        "latency_ms": dict(zip(["p50", "p90", "p95", "p99"], np.percentile(latency, [50, 90, 95, 99]))),
        "hz": 1000 / np.mean(latency),
    }
    for key in ("pattern", "raw", "monitor"):
        stats[key] = {
            **switch_metrics(rows, key, fps),
            "camera_accuracy": np.mean([r[key] == r["gt_camera"] for r in rows]),
            "wrist_recall": np.mean([r[key] == r["gt_camera"] for r in wrist]) if wrist else None,
        }
        selected = [r for r in rows if r[key] != "global"]
        stats[key]["wrist_precision"] = (
            np.mean([r[key] == r["gt_camera"] for r in selected]) if selected else None
        )
        for label, stages in (("transport", (6,)), ("dexterity", (4, 5)), ("pre_contact", (2, 3))):
            subset = [r for r in rows if r.get("gt_stage") in stages]
            if subset:
                stats[f"{label}_frames"] = len(subset)
                stats[key][f"{label}_camera_accuracy"] = np.mean([r[key] == r["gt_camera"] for r in subset])
        if key != "pattern":
            stats[key]["progress_regressions"] = sum(
                a["episode"] == b["episode"] and a["action"] == b["action"]
                and bool(b[f"{key}_progress"] < a[f"{key}_progress"])
                for a, b in zip(rows, rows[1:])
            )
            for label, parity in [("progress_mae", None), ("pick_mae", 0), ("place_mae", 1)]:
                errors = [abs(r[f"{key}_progress"] - r["gt_progress"]) for r in rows
                          if parity is None or r["gt_action"] % 2 == parity]
                stats[key][label] = np.mean(errors) if errors else None
    return stats


def load_plans(task, dataset, plan_root=None):
    """Only read episode-level plans. Never use frame labels to choose an action."""
    if task == "spelling":
        source = Path(plan_root or f"{dataset}_stage_rendered") / "render_stage_aware_summary.json"
        workers = json.loads(source.read_text())["worker_summaries"]
        return {
            int(result["episode_name"].split("_")[-1]): [
                instruction for letter in (result["target_word"] or "").lower()
                for instruction in (f"pick up the {letter} letter block",
                                    f"place {letter} to the target placement area")
            ]
            for worker in workers for result in worker["results"]
        }
    root = Path(plan_root or (dataset if task == "peg_in_hole" else f"{dataset}_subtask_raw"))
    plans = {}
    for line in (root / "meta/episodes.jsonl").read_text().splitlines():
        entry = json.loads(line)
        tasks = entry["tasks"]
        if task == "peg_in_hole":
            tasks = peg_plan(tasks[0])
        plans[entry["episode_index"]] = tasks if tasks and tasks[0].startswith("pick up") else []
    return plans


def peg_plan(instruction):
    """Expand the two transfers from the recorded reset prompt."""
    match = re.fullmatch(
        r"place the (.+?) into the (.+?), then insert the (.+?) into the (.+?)\.?",
        instruction.strip(), flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(f"Unrecognized peg instruction {instruction!r}")
    block, slot, peg, hole = match.groups()
    return [f"pick up the {block}", f"place {block} to the {slot}",
            f"pick up the {peg}", f"place {peg} to the {hole}"]


def resolve_replay(args):
    directory = Path(args.checkpoint).parent
    if args.dataset_root:
        dataset = args.dataset_root
    else:
        sources = json.loads((directory / "config.json").read_text())["dataset"]["sources"]
        dataset = next(src["root"] for src in sources if src["task"] == args.task)
    if args.episodes:
        episodes = [int(item) for item in args.episodes.split(",")]
    else:
        split = json.loads((directory / "split.json").read_text())
        episodes = split["sources"][args.task]["val_episodes"]
    return dataset, episodes, load_plans(args.task, dataset, args.plan_root)


def main():
    args = parse_args()
    dataset, episodes, plans = resolve_replay(args)
    paths = LeRobotPaths.from_root(dataset)
    config = load_reasoning_config(args.config)
    if args.prompt:
        config["agents"]["fast"]["prompt"] = args.prompt
    if args.use_force is not None:
        config["agents"]["fast"]["use_force"] = args.use_force
    monitor = VLMMonitor(config)
    router = RouterMonitor(checkpoint=args.checkpoint, device=args.device, single_frame=True)
    rows = []
    counts = {}
    for episode in episodes:
        frame = pd.read_parquet(paths.parquet_path(episode))
        gt = frame["stage_id_gt"].to_numpy()
        refs = references(gt)
        states = np.stack(frame["state"])
        low = np.concatenate([states, np.stack(frame["effort"])], axis=-1)
        plan = plans[episode]
        cursor = 0
        monitor.reset()
        router.reset()
        print(f"episode {episode}, {len(plan)} named actions", flush=True)
        for i, images in _frames(paths, episode, args.stride):
            # Letter videos contain one trailing image without a state sample.
            if i >= len(states):
                break
            placing = bool(cursor % 2)
            generic = cursor >= len(plan)
            destination = "in its basket" if args.task == "sorting" else "at the target"
            instruction = ((f"place the object {destination}" if placing else "pick up the next object")
                           if generic else plan[cursor])
            sample = MonitorInput(images, states[i], low_dim_window=_window(low, i),
                                  instruction=instruction, placing=placing, now=i / paths.fps)
            out = monitor.update(sample)
            predicted = router.update(sample)
            # Match the live API. The completion frame publishes the next instruction.
            if out.complete:
                cursor += 1
            if i < len(refs):
                action, progress = refs[i]
                rows.append(dict(
                    episode=episode, frame=i, gt_action=action, gt_progress=progress,
                    gt_stage=int(gt[i]), gt_camera=STAGE_CAMERA[gt[i]], pattern=STAGE_CAMERA[predicted.stage_id],
                    action=cursor, instruction_scored=instruction, generic=generic,
                    raw=max(out.camera_scores, key=out.camera_scores.get), raw_progress=out.visual_progress,
                    monitor="global" if out.complete else out.camera,
                    monitor_progress=0. if out.complete else out.progress,
                    completed=bool(out.complete), event=out.event, ms=1000 * monitor.last_latency_s,
                ))
        counts[episode] = {"predicted": cursor, "reference": refs[-1][0] + 1}
        print(f"observed {cursor} completions, reference {refs[-1][0]+1}", flush=True)
        if rows[-1]["episode"] != episode or rows[-1]["frame"] + args.stride < len(refs):
            raise RuntimeError("Truncated video")
    summary = dict(task=args.task, dataset=dataset, fps=paths.fps, prompt=monitor.style,
                   wait_for_retreat=monitor.wait_for_retreat,
                   config=args.config, use_force=monitor.use_force, contact_tracking=monitor.contact_tracking,
                   episodes=episodes, stride=args.stride, completions=counts, **summarize(rows, paths.fps))
    path = Path(args.out)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
