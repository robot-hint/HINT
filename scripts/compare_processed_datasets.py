"""Compare processed LeRobot datasets without changing either dataset.

All parquet values are checked. Identical video hashes prove exact equivalence;
otherwise videos are decoded to verify frame counts and compare sampled RGB.
Task indices are compared through their task text, with numeric remapping
reported separately.
Run with the same Python environment used for dataset processing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def read_summary(root):
    path = root / "render_stage_aware_summary.json"
    if not path.exists():
        return {}, {}
    summary = json.loads(path.read_text())
    episodes = {row["episode_name"]: row for worker in summary["worker_summaries"]
                for row in worker["results"]}
    return summary, episodes


def compare_quality(left, right):
    a = json.loads(Path(left["quality_report_path"]).read_text())
    b = json.loads(Path(right["quality_report_path"]).read_text())
    keys = ("target_labels", "target_categories", "target_placements")
    return {
        "plan_equal": all(a["initial_task_state"][k] == b["initial_task_state"][k] for k in keys),
        "observed_subtasks_equal": a["observed_subtask_count"] == b["observed_subtask_count"],
        "final_progress_equal": a["final_task_state"]["progress_idx"] == b["final_task_state"]["progress_idx"],
        "reference_success": left["success"], "candidate_success": right["success"],
        "reference_failed_segments": a["failed_segments"],
        "candidate_failed_segments": b["failed_segments"],
    }


def compare_video(paths, samples):
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    if hashes[0] == hashes[1]:
        with av.open(str(paths[0])) as container:
            frames = container.streams.video[0].frames
        return {"frames_equal": True, "byte_identical": True,
                "reference_frames": frames, "candidate_frames": frames,
                "sampled_frames": 0, "rgb_mae_255": 0.0, "max_sample_mae_255": 0.0}
    def decode(path):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.codec_context.thread_count = 1
            indices = set(np.linspace(0, max(0, stream.frames - 1), samples, dtype=int))
            frames = {}
            count = 0
            for count, frame in enumerate(container.decode(video=0), start=1):
                if count - 1 in indices:
                    frames[count - 1] = frame.to_ndarray(format="rgb24")
            return count, frames
    count_a, frames_a = decode(paths[0])
    count_b, frames_b = decode(paths[1])
    if count_a != count_b or frames_a.keys() != frames_b.keys():
        return {"frames_equal": False, "reference_frames": count_a, "candidate_frames": count_b}
    differences = [np.abs(frames_a[k].astype(np.float32) - frames_b[k].astype(np.float32)) for k in frames_a]
    return {"frames_equal": True, "byte_identical": False, "reference_frames": count_a, "candidate_frames": count_b,
            "sampled_frames": len(differences),
            "rgb_mae_255": float(np.mean([d.mean() for d in differences])),
            "max_sample_mae_255": float(max(d.mean() for d in differences))}


def compare_episode(reference, candidate, relative, video_samples, reference_rows, candidate_rows):
    a, b = pq.read_table(reference / relative), pq.read_table(candidate / relative)
    row = {"episode": relative.stem, "frames": len(a), "rows_equal": len(a) == len(b),
           "columns_equal": a.column_names == b.column_names, "non_guidance_mismatches": [], "guidance": {}}
    if not row["rows_equal"] or not row["columns_equal"]:
        return row
    tasks_a = {row["task_index"]: row["task"] for row in
               map(json.loads, (reference / "meta/tasks.jsonl").read_text().splitlines())}
    tasks_b = {row["task_index"]: row["task"] for row in
               map(json.loads, (candidate / "meta/tasks.jsonl").read_text().splitlines())}
    row["task_indices_equal"] = a["task_index"].equals(b["task_index"]) if "task_index" in a.column_names else True
    for name in a.column_names:
        if name == "task_index":
            if [tasks_a[i] for i in a[name].to_pylist()] != [tasks_b[i] for i in b[name].to_pylist()]:
                row["non_guidance_mismatches"].append("task_instruction")
            continue
        if "semantic_grounding" not in name:
            if not a[name].equals(b[name]):
                row["non_guidance_mismatches"].append(name)
            continue
        x = np.asarray(a[name].to_pylist(), dtype=np.float32).reshape(len(a), -1)
        y = np.asarray(b[name].to_pylist(), dtype=np.float32).reshape(len(b), -1)
        delta = np.abs(x - y)
        valid_x, valid_y = x.any(axis=1), y.any(axis=1)
        active = valid_x | valid_y
        union = np.maximum(x, y).sum(axis=1)
        intersection = np.minimum(x, y).sum(axis=1)
        iou = np.divide(intersection, union, out=np.ones_like(union), where=union > 0)
        row["guidance"][name] = {
            "mae": float(delta.mean()), "max_abs": float(delta.max()),
            "exact_frame_fraction": float((delta.max(axis=1) == 0).mean()),
            "validity_agreement": float((valid_x == valid_y).mean()),
            "active_frames": int(active.sum()),
            "active_weighted_iou": float(iou[active].mean()) if active.any() else 1.0,
        }
    if relative.stem in reference_rows and relative.stem in candidate_rows:
        row["quality"] = compare_quality(reference_rows[relative.stem], candidate_rows[relative.stem])
    row["videos"] = {}
    if video_samples:
        for camera in ("global", "left_wrist", "right_wrist"):
            video = Path("videos") / relative.parent.name / f"images.{camera}" / (relative.stem + ".mp4")
            row["videos"][camera] = compare_video((reference / video, candidate / video), video_samples)
    return row


def compare(reference, candidate, *, video_samples=20, workers=4, limit=None):
    reference_info = json.loads((reference / "meta/info.json").read_text())
    candidate_info = json.loads((candidate / "meta/info.json").read_text())
    left_files = sorted(p.relative_to(reference) for p in reference.glob("data/chunk-*/*.parquet"))
    right_files = sorted(p.relative_to(candidate) for p in candidate.glob("data/chunk-*/*.parquet"))
    left_summary, left_rows = read_summary(reference)
    right_summary, right_rows = read_summary(candidate)
    files = [p for p in left_files if p in right_files][:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda p: compare_episode(reference, candidate, p, video_samples, left_rows, right_rows), files))
    guidance = [value for row in rows for value in row["guidance"].values()]
    weighted = [(value, row["frames"]) for row in rows for value in row["guidance"].values()]
    guidance_frames = sum(count for _, count in weighted)
    video = [v for row in rows for v in row.get("videos", {}).values()]
    quality = [row["quality"] for row in rows if "quality" in row]
    structural = left_files == right_files and all(row["rows_equal"] and row["columns_equal"] and not row["non_guidance_mismatches"] for row in rows)
    info_keys = ("total_episodes", "total_frames", "fps", "features")
    metadata_equal = all(reference_info[k] == candidate_info[k] for k in info_keys)
    tasks_equal = [json.loads(line) for line in (reference / "meta/tasks.jsonl").read_text().splitlines()] == [json.loads(line) for line in (candidate / "meta/tasks.jsonl").read_text().splitlines()]
    active_count = sum(v["active_frames"] for v in guidance)
    metrics = {
        "structural_equal": structural, "metadata_equal": metadata_equal, "tasks_equal": tasks_equal,
        "episodes_compared": len(rows), "frames_compared": sum(r["frames"] for r in rows),
        "task_index_remapped_episodes": sum(not r.get("task_indices_equal", True) for r in rows),
        "frame_instructions_equal": all("task_instruction" not in r["non_guidance_mismatches"] for r in rows),
        "guidance_mean_mae": sum(v["mae"] * n for v, n in weighted) / guidance_frames if guidance_frames else None,
        "guidance_exact_frame_fraction": sum(v["exact_frame_fraction"] * n for v, n in weighted) / guidance_frames if guidance_frames else None,
        "guidance_validity_agreement": sum(v["validity_agreement"] * n for v, n in weighted) / guidance_frames if guidance_frames else None,
        "guidance_active_weighted_iou": sum(v["active_weighted_iou"] * v["active_frames"] for v in guidance) / active_count if active_count else None,
        "video_frame_counts_equal": all(v["frames_equal"] for v in video),
        "video_byte_identical_count": sum(v.get("byte_identical", False) for v in video),
        "videos_compared": len(video),
        "video_sample_mean_mae_255": float(np.mean([v["rgb_mae_255"] for v in video if v["frames_equal"]])) if video else None,
        "plans_equal": sum(q["plan_equal"] for q in quality),
        "quality_episodes_compared": len(quality),
        "reference_success_count": left_summary.get("success_episode_count"),
        "candidate_success_count": right_summary.get("success_episode_count"),
        "new_failed_episodes": [r["episode"] for r in rows if r.get("quality", {}).get("reference_success") and not r["quality"]["candidate_success"]],
    }
    return {"reference": str(reference), "candidate": str(candidate), "metrics": metrics, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-samples", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate, video_samples=args.video_samples, workers=args.workers, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
