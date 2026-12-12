"""Causal, stage-free monitoring for sorting, spelling and insertion."""
from PIL import Image
import numpy as np
import pytest
import yaml

from hint.agents.fast.monitor.vlm_monitor import VLMMonitor
from hint.agents.slow.semantic_grounder.selection import GroundingSelection
from hint.core.config_loader import load_reasoning_config
from hint.core.routing import ALL_CAMERAS, MultiCameraFrame
from hint.core.task_types import TaskState, TargetObject, PlacementCandidate
from hint.runtime import pipeline, session_state

CONFIG = "configs/inference/classify_slow_qwen_fast_vlm_remote.yaml"
IMAGES = dict.fromkeys(ALL_CAMERAS, Image.new("RGB", (640, 480)))


class Model:
    def score_choices(self, frames, questions):
        self.frames, self.questions = frames, questions
        return [.7, .1, .2][:len(frames)], [0.] * 5 + [1.] + [0.] * 4


def state(width=0., shoulder=1., arm=0):
    values = [0.] * 14
    values[arm * 7 + 1] = shoulder
    values[arm * 7 + 6] = width
    return values


@pytest.mark.parametrize("arm", [0, 1])
def test_handoff_preserves_action_and_progress(arm):
    model = Model()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=model)

    def step(i, width=0., shoulder=1., images=IMAGES):
        return monitor.predict(images, state(width, shoulder, arm) + [999.] * 14,
                               instruction="pick up the apple", placing=False, now=i / 5)

    assert step(0).progress == 0
    for i in range(1, 10):
        step(i, shoulder=i*.1)
    a = step(10)
    assert a.camera == "global"
    assert step(11, .08).camera == "global"
    b = step(12, .08)
    assert b.camera == ALL_CAMERAS[arm + 1]
    assert b.progress >= a.progress and not b.complete
    assert [im.size for im in model.frames] == [(384, 288), (160, 128), (160, 128)]
    for prompt, _ in model.questions:
        assert "pick up the apple" in prompt and "80" in prompt
        assert "999" not in prompt and "stage" not in prompt
    assert step(13, .07, images={"global": IMAGES["global"]}).camera == "global"
    assert not step(14, .06, .9).complete
    assert step(15, .06, .85).complete
    monitor.reset()
    assert step(15).progress == 0


def test_loss_and_empty_grasp_do_not_consume_target():
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    args = dict(instruction="pick up the apple", placing=False)
    assert monitor.predict(IMAGES, state(), now=0., global_lost=True, **args).camera == "global"
    assert monitor.predict(IMAGES, state(), now=.1, global_lost=True, **args).camera == "right_wrist"
    for i in range(2, 5):
        assert monitor.predict(IMAGES, state(), now=i/10, **args).camera == "right_wrist"
    monitor.predict(IMAGES, state(.09), now=.5, **args)
    assert not monitor.predict(IMAGES, state(0., .5), now=.6, **args).complete
    assert not monitor.predict(IMAGES, state(), now=monitor.start + 100, **args).complete


def test_live_pick_and_place_without_stage_config(tmp_path, monkeypatch):
    from hint.serving.monitor import monitor_fields, pattern_response

    config = load_reasoning_config(CONFIG)
    del config["stages"], config["stage_source"]
    config["tracker"]["backend"] = "bbox_mask"
    from types import SimpleNamespace
    clock = SimpleNamespace(now=0.)
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr("hint.agents.fast.monitor.vlm_monitor.time", clock)
    path = tmp_path / "monitor.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("REASONING_AGENT_CONFIG", str(path))
    monkeypatch.setattr("hint.agents.fast.monitor.vlm_monitor.get_vlm_backend", lambda *a, **k: Model())
    monkeypatch.setattr(pipeline, "_runtime", pipeline._Runtime())
    monkeypatch.setattr(pipeline, "_save_stage_outputs", lambda *a, **k: None)
    monkeypatch.setattr("hint.agents.fast.tracking.manager.resolve_grounding_selection",
                        lambda **kwargs: GroundingSelection((10, 10, 110, 110), "test"))
    task = TaskState(task_name="fruit_vegetable", target_labels=["apple", "lemon"],
                     target_placements=["pink_basket"] * 2, target_block_id=1, target_placement_id=3,
                     blocks=[TargetObject(i, [10, 10, 110, 110], label=name)
                             for i, name in enumerate(["apple", "lemon"], 1)],
                     placements=[PlacementCandidate(3, [1, 1, 120, 80], "pink_basket")])
    session_state.clear_task_state()
    session_state.set_task_state(task)

    def step(width, shoulder=1., fn=pipeline.run_pattern_update):
        clock.now += .2
        return fn(frames=MultiCameraFrame(IMAGES), robot_state=state(width, shoulder))

    try:
        first = step(0., fn=pipeline.run_stage_aware_frame_pipeline)
        assert first.tracker_valid["global"]
        candidate = pattern_response(step(.08))
        assert candidate.route_key == monitor_fields(first)["route_key"]
        wrist = step(.08)
        published = pattern_response(wrist)
        assert published.stage == published.route_key and published.stage_id is None
        assert published.route_key != candidate.route_key and published.needs_reasoning
        assert published.progress_scope == "subtask" and published.event == "view_changed"
        assert wrist.instruction == first.instruction == "pick up the apple"
        assert wrist.output_cameras == ("left_wrist",) and wrist.needs_reasoning
        assert wrist.epoch > first.metadata["epoch"]
        assert first.metadata["intent_version"] == wrist.metadata["intent_version"]
        reason = step(.08, fn=pipeline.run_reasoning_update)
        assert reason.epoch > published.epoch
        assert monitor_fields(reason)["route_key"] == published.route_key
        rendered = step(.08, fn=pipeline.run_render_update)
        assert monitor_fields(rendered)["route_key"] == published.route_key
        assert monitor_fields(rendered)["progress"] == published.progress
        assert rendered.tracker_valid["left_wrist"] and not rendered.tracker_valid["global"]
        assert not step(.05, .9).subtask_advanced
        for _ in range(2):
            assert not step(.05, .9).subtask_advanced
        place = step(.05, .9)
        assert pattern_response(place).event == "subtask_completed"
        assert pattern_response(place).intent_version != published.intent_version
        assert place.instruction == "place apple to the pink basket"
        assert task.progress_idx == 0 and place.prompt == "the pink basket"
        assert place.output_cameras == ("global",) and place.decision.progress == 0
        step(.05)
        step(.095)
        for _ in range(3):
            assert not step(.0).subtask_advanced
        assert step(.0).instruction == "pick up the lemon"
        assert task.progress_idx == 1 and task.placed_block_ids == [1]
        step(.08, 1.)
        for _ in range(4):
            step(.05, .9)
        step(.05)
        step(.095)
        for _ in range(3):
            step(0.)
        done = step(0.)
        assert task.progress_idx == 2 and done.output_cameras == () and not done.instruction
        idle = pattern_response(step(0.))
        assert not idle.instruction and idle.route_key == pattern_response(done).route_key
        assert idle.intent_version == pattern_response(done).intent_version
    finally:
        session_state.clear_task_state()


def test_reference_is_normalized_across_wrist_switch():
    from scripts.eval_vlm_router import references

    ref = references(np.array([1, 1, 2, 2, 2, 6, 6, 1, 3, 6, 6, 1]))
    assert ref[:5] == [(0, i / 4) for i in range(5)]
    assert ref[5:9] == [(1, 0.), (1, 1.), (2, 0.), (2, 1.)]
    assert len(ref) == 11


@pytest.mark.parametrize("ratio, expected", [(.1, "open_wrist"), (.8, "fallback")])
def test_wrist_seed_and_area_rejection(monkeypatch, ratio, expected):
    from hint.agents.fast.tracking.manager import TrackingManager

    class Tracker:
        name = "sam2_memory"

        def init_from_bbox(self, **kwargs):
            mask = np.zeros((100, 100), dtype=bool)
            mask[:int(100 * ratio)] = True
            return mask, kwargs["bbox_xyxy"]

    config = load_reasoning_config(CONFIG)
    config["tracker"]["backend"] = "bbox_mask"
    tracker = TrackingManager(config)
    tracker.backend = Tracker()
    wrist = tracker.states["left_wrist"]
    wrist.metadata["gripper_open"] = True
    monkeypatch.setattr("hint.agents.fast.tracking.manager.resolve_grounding_selection",
                        lambda **kwargs: GroundingSelection((10, 10, 30, 30), "fallback"))
    assert tracker.ground_camera(camera="left_wrist", image=Image.new("RGB", (100, 100)),
                                 prompt="the apple", frame_idx=1)
    assert wrist.metadata["grounding_source"] == expected


def test_old_monitor_imports():
    from hint.agents.fast.monitor.router_monitor import RouterMonitor
    from hint.agents.fast.monitor.vlm_monitor import VLMStagePredictor
    from hint.agents.fast.router.runtime.predictor import OnlineStagePredictor
    from hint.agents.fast.router.vlm import VLMStagePredictor as OldVLM

    assert OnlineStagePredictor is RouterMonitor
    assert OldVLM is VLMStagePredictor


def test_online_history_is_bounded_and_uses_previous_confirmed_decisions():
    cfg = load_reasoning_config(CONFIG)
    cfg["agents"]["fast"]["history_samples"] = 3
    model = Model()
    monitor = VLMMonitor(cfg, model=model)
    args = dict(instruction="pick up the apple", placing=False)
    for i in range(4):
        prev = monitor.predict(IMAGES, state(.01 * i), now=i / 10, **args)
    monitor.predict(IMAGES, state(.08, .8), now=.4, tracking_valid=True, **args)
    for prompt, _ in model.questions:
        assert "L jaw mm [20,30,80]" in prompt and "joint change deg [0,-11" in prompt
        assert f"Previous view global, track valid, progress {prev.progress:.2f}" in prompt
        assert "Elapsed 0.4s" in prompt and "typical duration 7s" in prompt
    monitor.predict(IMAGES, state(.08), now=.5, **args)
    monitor.predict(IMAGES, state(.08), now=.6, **args)
    assert "Previous view left_wrist" in model.questions[0][0]
    monitor.predict(IMAGES, state(.05), now=.7, instruction="place apple", placing=True)
    assert "Previous view global, track unknown, progress 0.00" in model.questions[0][0]
    assert "oldest first" not in model.questions[0][0]


def test_no_flicker_from_transient_loss_or_rapid_or_stale_votes():
    model = Model()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=model)

    def camera(t, lost):
        return monitor.predict(IMAGES, state(), now=t, global_lost=lost,
                               instruction="pick up the apple", placing=False).camera

    assert camera(0., True) == "global"
    assert "track lost" in model.questions[0][0]
    assert camera(.1, False) == "global"
    assert camera(.2, True) == "global"
    assert camera(.21, True) == "global"
    assert camera(1.5, True) == "global"
    assert "oldest first" not in model.questions[0][0]
    assert camera(1.6, True) == "right_wrist"
    with pytest.raises(ValueError, match="monotonic"):
        camera(1., False)


def test_completion_gate_resets_when_lift_evidence_disappears():
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    def done(t, width, shoulder):
        return monitor.predict(IMAGES, state(width, shoulder), instruction="pick up the apple",
                               placing=False, now=t).complete
    assert not done(0., .08, 1.)
    assert not done(.1, .07, .9)
    assert not done(.2, .08, 1.)
    for i in (3, 4, 5):
        assert not done(i / 10, .07, .9)
    assert done(.6, .07, .9)


def test_dense_window_is_context_only_and_never_leaks_force_or_past_action():
    from hint.agents.fast.monitor import MonitorInput, MonitorPrediction

    model = Model()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=model)
    window = [state(.123)] * 8 + [state(.042), state(.06), state(.07), state(.08)]
    def update(now, placing=False, with_effort=True):
        rows = [v + [999.] * 14 for v in window] if with_effort else window
        return monitor.update(MonitorInput(
            IMAGES, state(.08), low_dim_window=rows, now=now, placing=placing,
            instruction="place the apple" if placing else "pick up the apple",
        ))

    first = update(0.)
    assert isinstance(first, MonitorPrediction)
    assert first.progress_scope == "subtask" and first.stage_id is None
    assert first.camera == "global" and "30Hz" not in model.questions[0][0]
    assert update(.1).camera == "left_wrist"
    prompt = model.questions[0][0]
    assert "L gap 42-80 mm" in prompt and "999" not in prompt and "123" not in prompt
    monitor.reset()
    update(0., with_effort=False)
    update(.1, with_effort=False)
    assert model.questions[0][0] == prompt
    update(.2, placing=True)
    assert "30Hz" not in model.questions[0][0]
    update(1., placing=True)
    assert "30Hz" not in model.questions[0][0]


def test_router_and_vlm_accept_same_monitor_input(monkeypatch):
    from hint.agents.fast.monitor import MonitorInput, MonitorPrediction
    from hint.agents.fast.monitor.router_monitor import RouterMonitor

    router = RouterMonitor.__new__(RouterMonitor)
    def predict(images, low_dim, *, low_dim_window, **kwargs):
        assert images is IMAGES and low_dim == state() and len(low_dim_window) == 12
        return MonitorPrediction(stage_id=1, confidence=.99, progress=.2)
    monkeypatch.setattr(router, "predict", predict)
    sample = MonitorInput(IMAGES, state(), low_dim_window=[state()] * 12, instruction="pick up the apple")
    assert router.update(sample).progress_scope == "stage"
    assert VLMMonitor(load_reasoning_config(CONFIG), model=Model()).update(sample).progress_scope == "subtask"


def test_pattern_contract_preserves_trained_stage_and_actual_route():
    from hint.core.contracts import Event
    from hint.core.routing import StageDecision, StageRoute
    from hint.serving.monitor import pattern_response

    decision = StageDecision(1, 1, "free_move", "free_move", False,
                             StageRoute("free_move", ("global",), ""), progress=.3)
    item = pipeline.PatternUpdate(
        decision=decision, event=Event.CONTINUE, prompt="the apple", instruction="pick up the apple",
        subtask_advanced=False, needs_reasoning=False, output_cameras=(), stage_skipped=True,
        metadata={"episode_id": "test", "intent_version": 2}, frame_idx=4, epoch=2,
    )
    status = pattern_response(item)
    assert (status.stage, status.stage_id) == ("free_move", 1)
    assert status.progress_scope == "stage" and status.progress == .3
    assert status.cameras == [] and status.episode_id == "test"


def test_single_opening_spike_cannot_latch_an_arm_or_advance_progress():
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    def observe(i, width, arm=0):
        return monitor.predict(IMAGES, state(width, i * .01, arm), now=i / 10,
                               instruction="pick up the apple", placing=False)
    for i in range(34):
        observe(i, .02)
    spike = observe(34, .08)
    assert spike.progress < .68
    for i in range(35, 46):
        result = observe(i, .02)
        assert result.camera == "global" and not result.complete
    assert observe(46, .08, 1).camera == "global"
    assert observe(47, .08, 1).camera == "right_wrist"


PEG_CONFIG = "configs/inference/peg_in_hole_slow_qwen_fast_vlm_remote.yaml"


@pytest.mark.parametrize("enabled", [False, True])
def test_torque_is_optional_and_missing_input_falls_back(enabled):
    from hint.agents.fast.monitor import MonitorInput

    cfg = load_reasoning_config(PEG_CONFIG)
    cfg["agents"]["fast"]["use_force"] = enabled
    model = Model()
    monitor = VLMMonitor(cfg, model=model)
    pose = state(.007)
    vector = pose + [-1.04] * 14
    args = dict(placing=True, instruction="place the peg in the hole")
    monitor.update(MonitorInput(IMAGES, pose, now=0., low_dim_window=[vector] * 12, **args))
    for prompt, _ in model.questions:
        assert ("Torque Nm" in prompt) is enabled
        assert ("-1.04" in prompt) is enabled
        assert "basket" not in prompt
    # Single-vector API inputs take precedence over the resampled history.
    monitor.update(MonitorInput(IMAGES, pose, now=.1, low_dim=pose + [-2.03] * 14,
                                low_dim_window=[vector] * 12, **args))
    assert ("-2.03" in model.questions[0][0]) is enabled
    assert "-1.04" not in model.questions[0][0]
    for i, window in enumerate((None, [pose] * 12, [[0.] * 28] * 12), 2):
        out = monitor.update(MonitorInput(IMAGES, pose, now=i/10, low_dim_window=window, **args))
        assert not out.complete and out.camera == "global"
        assert "Torque Nm" not in model.questions[0][0]


@pytest.mark.parametrize("arm", [0, 1])
def test_transport_and_alignment_share_one_placement(arm):
    monitor = VLMMonitor(load_reasoning_config(PEG_CONFIG), model=Model())
    def step(i, shoulder, width=.007, elbow=-5.):
        pose = state(width, shoulder, arm)
        effort = [0.] * 14
        effort[arm*7+2] = elbow
        effort[arm*7+6] = -1.04
        return monitor.predict(IMAGES, pose, instruction="place peg to the hole", placing=True,
                               now=i / 10, low_dim_window=[pose + effort] * 12)
    # A lift and large torque alone never prove alignment.
    for i in range(16):
        assert step(i, 1.1 if i < 8 else 1., elbow=-7. if i < 10 else -2.).camera == "global"
    for i in range(16, 20):
        before = step(i, 1.25)
        assert before.camera == "global" and not before.complete
    assert step(20, 1.25, elbow=-4.).camera == "global"
    wrist = step(21, 1.25, elbow=-4.)
    assert wrist.camera == ALL_CAMERAS[arm+1] and wrist.open_wrist is None
    assert wrist.progress >= before.progress and not wrist.complete
    assert wrist.stage_id is None and wrist.progress_scope == "subtask"
    for i in range(22, 25):
        assert step(i, 1.25, width=.075).camera == wrist.camera
    for i in range(25, 27):
        assert not step(i, 1.25, width=.003).complete
    assert step(27, 1.25, width=.003).complete


def test_placement_without_torque_waits_for_sustained_slowdown():
    cfg = load_reasoning_config(PEG_CONFIG)
    cfg["agents"]["fast"]["use_force"] = False
    monitor = VLMMonitor(cfg, model=Model())
    def step(i):
        pose = state(.051, 1.1 if i < 8 else 1. if i < 16 else 1.25)
        return monitor.predict(IMAGES, pose, placing=True, instruction="place block to slot",
                               low_dim=pose + [-1.04] * 14, now=i/10)
    for i in range(23):
        assert step(i).camera == "global"
    assert step(23).camera == "global"
    assert step(24).camera == "global"
    assert step(25).camera == "left_wrist"


def test_peg_reference_merges_transport_and_dexterity():
    from scripts.eval_vlm_router import peg_plan, references

    labels = np.array([1, 2, 6, 6, 4, 4, 1, 3, 6, 5, 1])
    targets = references(labels)
    assert targets[2:6] == [(1, i/3) for i in range(4)]
    assert targets[8:] == [(3, 0.), (3, 1.)]
    plan = peg_plan("place the green block into the slot, then insert the white peg into the hole.")
    assert plan == ["pick up the green block", "place green block to the slot",
                    "pick up the white peg", "place white peg to the hole"]


def test_spelling_next_letter_can_start_with_jaw_still_open():
    cfg = load_reasoning_config("configs/inference/letter_slow_qwen_fast_vlm_remote.yaml")
    model = Model()
    monitor = VLMMonitor(cfg, model=model)
    def step(i, width, shoulder):
        return monitor.predict(IMAGES, state(width, shoulder), now=i/10,
                               instruction="place p to the target placement area", placing=True)
    for i in range(40):
        assert not step(i, .032, 1. + i/40).complete
    assert "board" in model.questions[-1][0] and "basket" not in model.questions[-1][0]
    for i in range(40, 48):
        assert not step(i, .065, 2.1 - (i-40)/10).complete
    assert not step(48, .065, 1.45).complete
    assert step(49, .065, 1.48).complete


def test_peg_config_filters_noise_and_detects_a_narrow_loaded_grasp():
    from hint.agents.fast.monitor.contact import read_effort
    cfg = load_reasoning_config(PEG_CONFIG)
    cfg["agents"]["fast"]["use_force"] = True
    monitor = VLMMonitor(cfg, model=Model())
    pose = state(.007)
    effort = [-1.04] * 14
    rows = [pose + effort, pose + [99.] * 14, pose + effort]
    assert np.allclose(read_effort(rows, None, elapsed=.2, fps=30), effort)
    def step(i, width):
        return monitor.predict(IMAGES, state(width), instruction="pick up the peg",
                               placing=False, now=i/10, low_dim_window=rows)
    for i in range(2):
        assert not step(i, .065).complete
    for i in range(2, 6):
        assert not step(i, .007).complete
    assert step(6, .007).complete
    monitor.reset()
    for i in range(10):
        assert not step(i, .08 if i < 2 else .001).complete


def test_deployment_window_selects_insertion_wrist_without_advancing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hint.serving.monitor import pattern_response
    from hint.core.contracts import Event

    model = Model()
    cfg = load_reasoning_config(PEG_CONFIG)
    cfg["tracker"]["backend"] = "bbox_mask"
    cfg["agents"]["fast"]["use_force"] = True
    cfg.pop("stages")
    cfg.pop("stage_source")
    path = tmp_path / "peg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    clock = SimpleNamespace(now=0.)
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr("hint.agents.fast.monitor.vlm_monitor.time", clock)
    monkeypatch.setattr("hint.agents.fast.monitor.vlm_monitor.get_vlm_backend", lambda *a, **kw: model)
    monkeypatch.setattr(pipeline, "_runtime", pipeline._Runtime())
    task = TaskState(task_name="peg_in_hole", target_labels=["red rectangular block", "white circular peg"],
                     target_placements=["black rectangular slot", "circular hole in the red rectangular block"],
                     progress_idx=1, target_block_id=2, target_placement_id=4)
    session_state.clear_task_state()
    session_state.set_task_state(task)
    runtime = pipeline.get_runtime()
    runtime.ensure_loaded(path)
    runtime.reset_for_task_if_needed(task)
    runtime.subtask_manager.placing = True

    def update(i):
        clock.now = i / 10
        pose = state(.007, 1.2 if i < 8 or i >= 16 else 1., arm=1)
        effort = [0.] * 14
        effort[9] = -5. if i < 20 else -4.
        effort[13] = -1.04
        result = pipeline.run_pattern_update(
            frames=MultiCameraFrame(IMAGES), robot_state=pose, config_path=path,
            low_dim_window=[pose + effort] * 12,
        )
        return pattern_response(result)
    try:
        for i in range(21):
            transport = update(i)
            assert transport.cameras == ["global"] and transport.stage_id is None
        aligned = update(21)
        assert "Torque Nm" in model.questions[0][0]
        assert "circular hole" in aligned.prompt and "white circular peg" in aligned.instruction
        assert aligned.instruction == transport.instruction and aligned.progress >= transport.progress
        assert aligned.intent_version == transport.intent_version and aligned.route_key != transport.route_key
        assert aligned.cameras == ["right_wrist"] and aligned.needs_reasoning
        assert aligned.event == Event.VIEW_CHANGED
        assert task.progress_idx == 1 and runtime.subtask_manager.placing
        assert not runtime.tracker_manager.states["right_wrist"].metadata.get("gripper_open")
    finally:
        session_state.clear_task_state()


def test_thin_peg_release_spike_cannot_complete_insertion():
    monitor = VLMMonitor(load_reasoning_config(PEG_CONFIG), model=Model())
    for i in range(40):
        width = .06 if i == 25 else .007
        out = monitor.predict(IMAGES, state(width, i/50), placing=True,
                              instruction="place peg to the hole", now=i/10)
        assert not out.complete


def test_replay_metrics_distinguish_transport_from_dexterity():
    from scripts.eval_vlm_router import summarize
    rows = []
    for i, expected in enumerate(("global", "global", "right_wrist", "right_wrist")):
        rows.append(dict(episode=1, frame=i, gt_stage=6 if i < 2 else 5, gt_camera=expected,
                         action=1, gt_action=1, generic=False, gt_progress=.5, ms=60,
                         raw="global", pattern=expected, monitor="global" if i<3 else "right_wrist",
                         raw_progress=.5, monitor_progress=.5))
    stats = summarize(rows, 30)
    assert stats["transport_frames"] == stats["dexterity_frames"] == 2
    assert stats["monitor"]["transport_camera_accuracy"] == 1
    assert stats["monitor"]["dexterity_camera_accuracy"] == .5
    assert stats["monitor"]["wrist_precision"] == 1
    assert stats["monitor"]["wrist_recall"] == .5
