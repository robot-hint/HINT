"""Score completed replay outputs against classify_mixed_subtask and encode paired videos."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

import av
import cv2
import numpy as np
import pandas as pd

from eval_vlm_router import ALL_CAMERAS, LeRobotPaths, STAGE_CAMERA, boundary_metrics, references


def text(image, msg, x, y, size=.55, color=(235, 237, 242)):
    cv2.putText(image, msg, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def panel(episode, row, current, ref, label, gt_cam, fps, length):
    img = np.full((724, 1088, 3), (27,21,18), dtype=np.uint8)
    i = row["frame"]
    mint, gold = (168,236,85), (76,196,255)
    text(img, f"CLASSIFY    /    EP {episode:03d}        FRAME {i:04d}     {i/fps:05.1f} s", 24, 33, .65)
    for j, name in enumerate(("GLOBAL", "LEFT WRIST", "RIGHT WRIST")):
        text(img, name, 233+j*286, 69, .52, (178,166,154))
    for n, (views, camera, title, instruction, color) in enumerate((
            (current, row["camera"], "QWEN  2B + 8B", row["instruction"] or "complete", mint),
            (ref, gt_cam, "REFERENCE", label, gold))):
        y = 85 + n*314
        text(img, title, 23,y+32,.62,color)
        text(img, camera or "idle",23,y+70,.56)
        if n == 0:
            text(img, f'progress   {row["progress"] or 0:.2f}', 23,y+110)
            text(img, row["source"] or "-",23,y+145,.48)
            text(img, "MASK OK" if row["valid"] else ("NO MASK" if camera else "DONE"),
                 23,y+188,.54,color if row["valid"] or not camera else (94,95,255))
            if row["reason_ms"]:
                text(img, "/reason",23,y+227,.57,gold)
        else:
            text(img, "classify_mixed",23,y+112,.53)
            text(img, "_subtask",23,y+139,.53)
        for j, view in enumerate(views):
            x = 232+j*286
            img[y:y+268,x:x+268] = cv2.resize(view,(268,268),interpolation=cv2.INTER_LINEAR)
            if ALL_CAMERAS[j] == camera:
                cv2.rectangle(img, (x-3,y-3), (x+270,y+270), color, 3)
        text(img, instruction,232,y+295,.72,color)
    text(img, "SUBTASK MATCH" if row["instruction"]==label else "SUBTASK DIFF", 808,33,.58,
         mint if row["instruction"]==label else gold)
    cv2.rectangle(img,(0,719),(round(1087*i/length),723),mint,-1)
    return img


def encode(path, fps):
    return subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
                             "-s","1088x724","-r",str(fps),"-i","-","-an","-c:v","libx264",
                             "-threads","4","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",
                             "-movflags","+faststart",str(path)], stdin=subprocess.PIPE)


def compare(folder, reference):
    record = json.loads((folder/"replay.json").read_text())
    episode, fps, stride = (record[k] for k in ("episode","fps","stride"))
    rendered = np.load(folder/"render_bgr.npy", mmap_mode="r")
    with np.load(folder/"masks.npz") as arrays:
        maps = arrays["maps"]
    df = pd.read_parquet(reference.parquet_path(episode))
    assert len(df)==record["length"] and fps==reference.fps
    tasks = {r["task_index"]: r["task"] for r in map(json.loads,(reference.root/"meta/tasks.jsonl").read_text().splitlines())}
    labels = df.task_index.map(tasks)
    stages = df.stage_id_gt.to_numpy()
    refs = references(stages)
    scores, changes = [], []
    first_for_action = {}
    expected = {}
    for i,(action, _) in enumerate(refs):
        expected.setdefault(action, i)
    with ExitStack() as stack:
        videos = [stack.enter_context(av.open(str(reference.video_file_path("images."+c, episode)))) for c in ALL_CAMERAS]
        proc = stack.enter_context(encode(folder/"comparison.mp4", fps/stride))
        for i, frames in enumerate(zip(*(v.decode(video=0) for v in videos))):
            if i % stride or i >= len(df):
                continue
            j = i//stride
            row = record["rows"][j]
            assert i == row["frame"]
            views = [f.to_ndarray(format="bgr24") for f in frames]
            camera = STAGE_CAMERA[stages[i]] if i < len(refs) else None
            label = labels[i] if camera else "idle (reference tail)"
            img = panel(episode,row,rendered[j],views,label,camera,fps,len(df))
            proc.stdin.write(img.tobytes())
            if row["changed"]:
                cv2.imwrite(str(folder/f'route_{i:04d}.jpg'),img)
                changes.append({k:row[k] for k in ("frame","action","camera","instruction","event","valid","source")})
                if row["camera"]:
                    first_for_action.setdefault(row["action"],row)
            if camera is None:
                continue
            action = refs[i][0]
            same = row["camera"]==camera
            truth = np.stack(df[camera+"_semantic_grounding"][i])>0
            pred = maps[j]>0
            iou = float((truth & pred).sum()/max(1,(truth | pred).sum())) if same else 0.
            scores.append(dict(frame=i, episode=episode, action=row["action"], gt_action=action,
                               phase="place" if action%2 else "pick" if camera=="global" else "wrist",
                               gt_camera=camera, monitor=row["camera"], camera_match=same,
                               instruction=row["instruction"], gt_instruction=label,
                               instruction_match=row["policy"]==label,
                               mask_valid=row["valid"], reason_calls=len(row["reason_ms"]),
                               frozen=row["frozen"], grid_iou=iou, matched_grid_iou=iou if same else None))
        assert j+1 == len(record["rows"]) == len(rendered)
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    data = pd.DataFrame(scores)
    data.to_csv(folder/"comparison.csv",index=False)
    actions = []
    for action, frame in expected.items():
        pred = first_for_action.get(action,{})
        actions.append(dict(action=action,reference=labels[frame],reference_frame=frame,
                            predicted=pred.get("instruction"),frame=pred.get("frame"),
                            match=pred.get("instruction")==labels[frame]))
    pd.DataFrame(actions).to_csv(folder/"subtasks.csv",index=False)
    rows = record["rows"]
    active = [r for r in rows if r["camera"]]
    wrist = [r for r in active if r["camera"]!="global"]
    place = [r for r in active if r["action"]%2]
    summary = dict(episode=episode,frames=len(rows),active_reference=len(scores),
                   correct=sum(bool(r["match"]) for r in actions), expected=len(actions),
                   generated=len(first_for_action), completed=sum(r["event"]=="subtask_completed" for r in rows),
                   policy_accuracy=data.instruction_match.mean(),camera_accuracy=data.camera_match.mean(),
                   grid_iou=data.grid_iou.mean(),phase_iou=data.groupby("phase").matched_grid_iou.mean().to_dict(),
                   boundaries=boundary_metrics(scores,fps),changes=changes,
                   wrist_init=sum(r["changed"] for r in wrist),wrist_init_miss=sum(r["changed"] and not r["valid"] for r in wrist),
                   wrist_missing=sum(not r["valid"] for r in wrist),wrist_frames=len(wrist),
                   place_sam=sum(r["valid"] and r["render_mode"]=="sam2" for r in place),place_frames=len(place),
                   reason=sum(len(r["reason_ms"]) for r in rows),pending=sum(r["pending"] for r in rows),
                   slow_calls=len(record["generations"]),slow_after_reset=sum(r["endpoint"]!="reset" for r in record["generations"]))
    (folder/"metrics.json").write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k not in ("changes","boundaries")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("/dataset/robot/real_world/piper/lerobot/classify/classify_mixed_subtask"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    args = parser.parse_args()
    for ep in args.episodes:
        compare(args.out/f"ep{ep:03d}",LeRobotPaths.from_root(args.reference))
