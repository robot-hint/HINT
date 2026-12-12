"""Replay the Piper split endpoints on recorded RGB and proprioception at 10 Hz."""
import argparse
import base64
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from starlette.datastructures import UploadFile

from eval_vlm_router import ALL_CAMERAS, LeRobotPaths, _frames, _window
from hint.runtime import pipeline, session_state
from hint.tools.vlm.backend import initialize_vlm_backend
from hint.core.config_loader import load_reasoning_config


def jpeg(image):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def replay(args, episode, slow):
    from hint.serving import api_server as api

    folder = args.out / f"ep{episode:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = LeRobotPaths.from_root(args.dataset)
    fps = paths.fps
    rows = (args.dataset / "meta/episodes.jsonl").read_text().splitlines()
    goal = next(json.loads(line)["tasks"][0] for line in rows if json.loads(line)["episode_index"] == episode)
    df = pd.read_parquet(paths.parquet_path(episode), columns=["state", "effort"])
    low = np.c_[np.stack(df.state), np.stack(df.effort)]
    masks, maps, images_out, results, generations = [], [], [], [], []
    last_route, last_reason = None, -fps
    generate = slow.generate

    def log_generation(*a, **kw):
        start = time.perf_counter()
        reply = generate(*a, **kw)
        generations.append(dict(frame=i, endpoint=endpoint, ms=(time.perf_counter()-start)*1000, reply=reply))
        return reply

    with patch.object(slow, "generate", log_generation), patch.object(pipeline, "_save_stage_outputs"):
        for i, images in _frames(paths, episode, args.stride):
            if i >= len(low):
                break
            payloads = {k: jpeg(v) for k, v in images.items()}
            state = json.dumps(low[i, :14].tolist())

            def inputs():
                return dict(robot_state=state, **{k+"_image": UploadFile(BytesIO(v)) for k, v in payloads.items()})

            if i == 0:
                endpoint = "reset"
                start = time.perf_counter()
                api.reset_route(image=UploadFile(BytesIO(payloads["global"])), robot_state=state,
                                prompt=goal, task_context=None, task_instruction=None)
                reset_ms = (time.perf_counter()-start)*1000
                task = session_state.get_task_state()
                (folder/"plan.json").write_text(session_state.dump_task_state(task))
                print(episode, "reset", round(reset_ms), task.target_labels, task.target_placements, flush=True)
                runtime = pipeline.get_runtime()
                runtime.ensure_loaded()
                monitor = runtime.fast_agent.monitor
                update = monitor.update
                # Use sensor time so offline GPU/encoder throughput cannot change debounce.
                monitor.update = lambda sample: update(replace(sample, now=i/fps))

            endpoint = "pattern"
            status = api.pattern_route(**inputs(), low_dim_window=json.dumps(_window(low, i).tolist()),
                                       low_dim=None, effort=None, prompt=goal, task_instruction=None)
            changed = last_route != status.route_key
            last_route = status.route_key
            reason_ms = []
            # Piper selective mode, confirm_frames=1, reground_sec=1.
            need = status.needs_reasoning and (changed or i-last_reason >= fps)
            for attempt in range(3 if i == 0 else 1):
                if need:
                    endpoint = "reason"
                    start = time.perf_counter()
                    api.reason_route(**inputs())
                    reason_ms.append((time.perf_counter()-start)*1000)
                    last_reason = i
                endpoint = "render"
                rendered = api.render_route(**inputs(), model_input_resolution=None)
                need = rendered.needs_reasoning
                if not need:
                    break
            cam = rendered.cameras[0] if rendered.cameras else None
            track = runtime.tracker_manager.states.get(cam)
            valid = bool(track and track.valid)
            mask = track.mask if valid else np.zeros((1,1), bool)
            masks.append(cv2.resize(mask.astype(np.uint8), (224,224), interpolation=cv2.INTER_NEAREST))
            att = rendered.semantic_grounding.get(cam) if cam else None
            maps.append(att.attention_map if att else np.zeros((16,16)))
            images_out.append([cv2.imdecode(np.frombuffer(base64.b64decode(rendered.rendered_images[k]),
                                                         np.uint8), cv2.IMREAD_COLOR) for k in ALL_CAMERAS])
            action = task.progress_idx*2 + int(runtime.subtask_manager.placing)
            meta = track.metadata if track else {}
            row = dict(frame=i, action=action, instruction=rendered.instruction,
                       policy=rendered.instruction if rendered.pass_instruction_to_policy and rendered.instruction else goal,
                       camera=cam, progress=rendered.progress, event=status.event.value,
                       changed=changed, route=status.route_key, needs_reasoning=status.needs_reasoning,
                       reason_ms=reason_ms, pending=need, valid=valid, area=float(mask.mean()),
                       frozen=meta.get("tracking_frozen",False), source=meta.get("grounding_source"),
                       render_mode=meta.get("render_mode"), monitor_ms=status.monitor_ms, render_ms=rendered.timing_ms)
            results.append(row)
            if changed or reason_ms or (cam and not valid):
                print(episode, i, action, cam, row["instruction"], row["source"], row["render_mode"],
                      round(row["area"],3), "pending", need, flush=True)
    assert len(results) == len(range(0,len(low),args.stride))
    record = dict(episode=episode, goal=goal, fps=fps, stride=args.stride, length=len(low),
                  reset_ms=reset_ms, generations=generations, rows=results)
    (folder/"replay.json").write_text(json.dumps(record, indent=2))
    np.savez_compressed(folder/"masks.npz", masks=np.asarray(masks), maps=np.asarray(maps,dtype=np.float32))
    np.save(folder/"render_bgr.npy", np.asarray(images_out))
    print("DONE", episode, len(results), "frames", len(generations), "Qwen8B generations", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=Path("/dataset/robot/real_world/piper/lerobot/classify/classify_mixed"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--stride", type=int, default=3)
    args = p.parse_args()
    os.environ["REASONING_AGENT_CONFIG"] = str(args.config.resolve())
    os.environ["REASONING_AGENT_RENDER_IMAGE_DIR"] = str(args.out.resolve()/"live"/str(os.getpid()))
    slow = initialize_vlm_backend(load_reasoning_config(args.config))
    for ep in args.episodes:
        replay(args, ep, slow)


if __name__ == "__main__":
    main()
