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

CONFIG = "configs/inference/local/classify_slow_qwen_fast_vlm_local.yaml"
IMAGES = dict.fromkeys(ALL_CAMERAS, Image.new("RGB", (640, 480)))


class DeployWindow:
    """Test sender providing the last 12 samples at 30 Hz for each request."""

    def __init__(self):
        self.rows = []

    def __call__(self, row):
        self.rows = (self.rows + [row[:28]] * (3 if self.rows else 12))[-12:]
        return self.rows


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
    window = DeployWindow()
    model = Model()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=model)

    def step(i, width=0., shoulder=1., images=IMAGES):
        return monitor.predict(images, state(width, shoulder, arm) + [999.] * 14,
                               instruction="pick up the apple", placing=False, now=i / 5,
                               low_dim_window=window(state(width, shoulder, arm)))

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
    assert not step(15, .06, .85).complete
    assert step(16, .06, .85).complete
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
    assert not monitor.predict(IMAGES, state(), now=100., **args).complete


def test_live_pick_and_place_without_stage_config(tmp_path, monkeypatch):
    window = DeployWindow()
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
        pose = state(width, shoulder)
        dense = window(pose)
        extra = {"low_dim_window": dense} if fn == pipeline.run_pattern_update else {}
        return fn(frames=MultiCameraFrame(IMAGES), robot_state=pose, **extra)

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
        assert not step(.0).needs_reasoning
        recovery = pattern_response(step(.0))
        assert recovery.event == "execution_failed" and recovery.needs_reasoning
        assert recovery.instruction == first.instruction and task.progress_idx == 0
        assert recovery.intent_version == published.intent_version
        assert recovery.cameras == ["global"]
        step(.0, fn=pipeline.run_reasoning_update)
        assert not step(.0).needs_reasoning
        step(.08)
        assert step(.08).needs_reasoning
        step(.08, fn=pipeline.run_reasoning_update)
        step(.08, fn=pipeline.run_render_update)
        assert not step(.05, .9).subtask_advanced
        assert not step(.05, .9).subtask_advanced
        place = step(.05, .9)
        assert pattern_response(place).event == "subtask_completed"
        assert pattern_response(place).intent_version != published.intent_version
        assert place.instruction == "place apple to the pink basket"
        assert task.progress_idx == 0 and place.prompt == "the pink basket"
        assert place.output_cameras == ("global",) and place.decision.progress == 0
        assert place.needs_reasoning
        step(.05)
        step(.095)
        step(.095)
        assert not step(.0).subtask_advanced
        assert step(.0).instruction == "pick up the lemon"
        assert task.progress_idx == 1 and task.placed_block_ids == [1]
        step(.08, 1.)
        step(.08, 1.)
        for _ in range(3):
            step(.05, .9)
        step(.05)
        step(.095)
        step(.095)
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


@pytest.mark.parametrize("ratio, width, expected", [
    (.1, 50, "open_wrist"), (.8, 50, "fallback"), (.29, 99, "fallback"),
])
def test_wrist_seed_rejects_background(monkeypatch, ratio, width, expected):
    from hint.agents.fast.tracking.manager import TrackingManager

    class Tracker:
        name = "sam2_memory"

        def init_from_bbox(self, **kwargs):
            mask = np.zeros((100, 100), dtype=bool)
            mask[:int(100 * ratio)] = True
            if "point_xy" in kwargs:
                return mask, (0, 0, width, 99)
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


def test_prompt_uses_current_deploy_window_and_previous_confirmed_decisions():
    cfg = load_reasoning_config(CONFIG)
    model = Model()
    monitor = VLMMonitor(cfg, model=model)
    args = dict(instruction="pick up the apple", placing=False)
    for i in range(4):
        prev = monitor.predict(IMAGES, state(.01 * i), now=i / 10, **args)
    rows = [state(.02), state(.03), state(.08, .8)]
    monitor.predict(IMAGES, state(.08, .8), now=.4, low_dim_window=rows, tracking_valid=True, **args)
    for prompt, _ in model.questions:
        assert "L jaw mm [20,30,80]" in prompt and "joint change deg [0,-11" in prompt
        assert f"Previous view global, track valid, progress {prev.progress:.2f}" in prompt
        assert "Elapsed" not in prompt and "typical duration" not in prompt
    monitor.predict(IMAGES, state(.08), now=.5, **args)
    monitor.predict(IMAGES, state(.08), now=.6, **args)
    assert "Previous view left_wrist" in model.questions[0][0]
    monitor.predict(IMAGES, state(.05), now=.7, instruction="place apple", placing=True)
    assert "Previous view global, track unknown, progress 0.00" in model.questions[0][0]
    assert "oldest first" not in model.questions[0][0]


def test_deploy_window_replaced_on_each_request_and_never_extended():
    cfg = load_reasoning_config(CONFIG)
    cfg["agents"]["fast"]["use_force"] = True
    monitor = VLMMonitor(cfg, model=Model())
    args = dict(instruction="pick up the apple", placing=False)
    rows = np.array([state(.001 * i) + [-i] * 14 for i in range(12)])
    monitor.predict(IMAGES, rows[-1, :14], now=0., low_dim_window=rows, **args)
    assert len(monitor.previous_window.states) == 1
    monitor.predict(IMAGES, rows[-1, :14], now=.41, low_dim_window=rows, **args)
    previous = monitor.previous_window
    rows[:] = 0  # A sender may reuse its buffer after returning.
    assert previous.states.shape == (12, 14) and previous.states[-1, 6] == .011
    assert previous.effort[2] == -10
    # Short current windows must not be backfilled, even with a valid predecessor.
    short = [state(.013), state(.014)]
    monitor.predict(IMAGES, short[-1], now=.51, low_dim_window=short, **args)
    assert np.array_equal(monitor.previous_window.states, short)
    assert monitor.previous_window.efforts is None
    assert monitor.previous_window.velocity() is None
    for i in range(6, 10):
        monitor.predict(IMAGES, state(.015), now=i / 10, **args)
        assert monitor.previous_window is None
        assert "oldest first" not in monitor.model.questions[0][0]
    monitor.predict(IMAGES, short[-1], now=1., low_dim_window=short, **args)
    monitor.reset()
    assert monitor.previous_window is None


def test_motion_uses_deploy_sample_spacing_regardless_of_inference_jitter():
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    args = dict(instruction="pick up the apple", placing=False)
    rows = [state(.002*i, 1. + .01*i) + [77.] * 14 for i in range(12)]
    for now in (0., .4, .51, .792, 1.21):
        monitor.predict(IMAGES, rows[-1][:14], now=now, low_dim_window=rows, **args)
        snapshot = monitor.previous_window
        assert snapshot.efforts is None
        if now:
            assert np.isclose(snapshot.velocity()[6], .06)
            assert np.isclose(snapshot.velocity(.3)[1], .3)
    # A gap discards pre-interruption rows, even if the client sends a full window.
    monitor.predict(IMAGES, rows[-1][:14], now=2., low_dim_window=rows, **args)
    assert len(monitor.previous_window.states) == 1


def test_trained_router_only_pads_from_this_request():
    from hint.agents.fast.monitor.router_monitor import RouterMonitor

    router = RouterMonitor.__new__(RouterMonitor)
    router.low_history, router.low_dim = 4, 14
    rows = [state(.001 * i) for i in range(6)]
    assert np.allclose(router._request_window(state(), rows), rows[-4:])
    assert np.allclose(router._request_window(state(), rows[4:]), [rows[4]] * 3 + [rows[5]])
    assert np.allclose(router._request_window(state(.08), None), [state(.08)] * 4)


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
    window = DeployWindow()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    def done(t, width, shoulder):
        return monitor.predict(IMAGES, state(width, shoulder), instruction="pick up the apple",
                               placing=False, now=t, low_dim_window=window(state(width, shoulder))).complete
    assert not done(-.1, 0., 1.)
    assert not done(0., .08, 1.)
    assert not done(.1, .08, 1.)
    assert not done(.2, .07, .9)
    assert not done(.3, .07, .9)
    assert not done(.4, .07, 1.)
    assert not done(.5, .07, .9)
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
    # The first sample is already open. Only the next dense window shows
    # opening, so it starts the two-observation debounce.
    assert update(.1).camera == "global"
    prompt = model.questions[0][0]
    assert update(.2).camera == "left_wrist"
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


def test_data_and_live_presets_share_agent_settings(tmp_path):
    from hint.core.config_loader import PROJECT_ROOT

    root = PROJECT_ROOT / "configs"
    data = root / "data/classify_slow_qwen_fast_router.yaml"
    fast = root / "agent/fast/vlm.yaml"
    replay = tmp_path / "replay.yaml"
    replay.write_text(yaml.safe_dump({"extends": [str(data), str(fast)]}))
    offline = load_reasoning_config(replay)
    live = load_reasoning_config(CONFIG)
    assert offline["stage_source"]["mode"] == "annotation"
    assert live["stage_source"]["predict"] is None
    assert offline["grounding"]["qwen"]["output_mode"] == "json"
    assert live["grounding"]["qwen"]["output_mode"] == "flat_array"
    for cfg, prefix in [(offline, "/data/"), (live, "/mnt/hzx/")]:
        assert cfg["vlm"]["model_path"].startswith(prefix)
        assert cfg["agents"]["fast"]["model"]["model_path"].startswith(prefix)
        assert cfg["agents"]["fast"]["mode"] == "pick_place"
        assert cfg["vlm"]["model_path"] != cfg["agents"]["fast"]["model"]["model_path"]


def load_peg_vlm():
    """Insertion monitor settings. The remote VLM preset is no longer shipped."""
    from hint.core.config_loader import deep_merge_mappings

    base = load_reasoning_config("configs/inference/remote/peg_in_hole_slow_qwen_fast_router_remote.yaml")
    base = deep_merge_mappings(base, load_reasoning_config("configs/agent/fast/vlm.yaml"))
    return deep_merge_mappings(base, {
        "task": {"plan_from_prompt": True},
        "visual_steering_interface": {"agent_output_resolution": [224, 224]},
        "stage_source": {"predict": None},
        "stage_aware": {
            "skip_stages": [],
            "progress_gate": False,
            "free_move_grounding_delay_frames": 0,
        },
        "agents": {"fast": {
            "use_force": True,
            "contact_tracking": True,
            "min_grasp_width": 0.004,
        }},
    })


@pytest.mark.parametrize("enabled", [False, True])
def test_torque_is_optional_and_missing_input_falls_back(enabled):
    from hint.agents.fast.monitor import MonitorInput

    cfg = load_peg_vlm()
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
    if enabled:
        assert np.allclose(monitor.previous_window.effort, -2.03)
    else:
        assert monitor.previous_window.effort is None
    for i, window in enumerate((None, [pose] * 12, [[0.] * 28] * 12), 2):
        out = monitor.update(MonitorInput(IMAGES, pose, now=i/10, low_dim_window=window, **args))
        assert not out.complete and out.camera == "global"
        assert "Torque Nm" not in model.questions[0][0]


@pytest.mark.parametrize("arm", [0, 1])
def test_transport_and_alignment_share_one_placement(arm):
    monitor = VLMMonitor(load_peg_vlm(), model=Model())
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
    assert not step(25, 1.25, width=.003).complete
    assert step(26, 1.25, width=.003).complete


def test_placement_without_torque_needs_fine_motion_after_lowering():
    window = DeployWindow()
    cfg = load_peg_vlm()
    cfg["agents"]["fast"]["use_force"] = False
    monitor = VLMMonitor(cfg, model=Model())
    def step(i, adjust):
        pose = state(.051, 1.1 if i < 8 else 1. if i < 16 else 1.25)
        if adjust:
            pose[2] = max(0, i - 19) * .003
        return monitor.predict(IMAGES, pose, placing=True, instruction="place block to slot",
                               low_dim=pose + [-1.04] * 14, now=i/10, low_dim_window=window(pose))
    for i in range(60):
        assert step(i, False).camera == "global"
    monitor.reset()
    for i in range(25):
        assert step(i, True).camera == "global"
    assert step(25, True).camera == "left_wrist"


def test_confident_insertion_view_waits_for_lateral_adjustment_during_pause():
    window = DeployWindow()
    class Wrist(Model):
        def score_choices(self, frames, questions):
            return [.01, .98, .01], [0.] * 9 + [1.]

    monitor = VLMMonitor(load_peg_vlm(), model=Wrist())

    def step(i, yaw=0.):
        pose = state(.025, 1. if i < 2 else 1.25)
        pose[0] = yaw
        return monitor.predict(IMAGES, pose, now=i/10, placing=True, instruction="place peg",
                               low_dim_window=window(pose))

    for i in range(30):
        assert step(i).camera == "global"
    assert step(30, .003).camera == "global"
    assert step(31, .006).camera == "left_wrist"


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
    window = DeployWindow()
    cfg = load_reasoning_config("configs/inference/local/letter_slow_astra_fast_vlm_local.yaml")
    model = Model()
    monitor = VLMMonitor(cfg, model=model)
    def step(i, width, shoulder):
        return monitor.predict(IMAGES, state(width, shoulder), now=i/10,
                               instruction="place p to the target placement area", placing=True,
                               low_dim_window=window(state(width, shoulder)))
    for i in range(40):
        assert not step(i, .032, 1. + i/40).complete
    assert "board" in model.questions[-1][0] and "basket" not in model.questions[-1][0]
    for i in range(40, 48):
        assert not step(i, .065, 2.1 - (i-40)/10).complete
    assert not step(48, .065, 1.45).complete
    for i in range(49, 69):
        assert not step(i, .065, 1.45).complete
    assert not step(69, .065, 1.48).complete
    assert step(70, .065, 1.52).complete


def test_spelling_pause_mid_retreat_does_not_finish_placement():
    cfg = load_reasoning_config("configs/inference/local/letter_slow_astra_fast_vlm_local.yaml")
    monitor = VLMMonitor(cfg, model=Model())
    def step(i, width, shoulder):
        return monitor.predict(IMAGES, state(width, shoulder), now=i / 5,
                               instruction="place the letter", placing=True)
    step(0, .032, 2.2)
    step(1, .07, 2.2)
    step(2, .07, 2.2)
    for i in range(3, 40):
        assert not step(i, .002, 1.65).complete
    assert not step(40, .002, .65).complete
    assert step(41, .002, .65).complete


def test_early_alignment_can_request_wrist_before_any_duration_threshold():
    window = DeployWindow()
    monitor = VLMMonitor(load_peg_vlm(), model=Model())
    def step(i):
        pose = state(.025, 1. if i < 2 else 1.25)
        effort = [0.] * 14
        effort[2], effort[6] = (-5. if i < 7 else -4.), -1.
        return monitor.predict(IMAGES, pose, now=i / 10, placing=True,
                               instruction="place peg", low_dim=pose + effort, low_dim_window=window(pose + effort))
    for i in range(8):
        assert step(i).camera == "global"
    aligned = step(8)
    assert aligned.camera == "left_wrist" and not aligned.complete


def test_peg_config_filters_noise_and_detects_a_narrow_loaded_grasp():
    window = DeployWindow()
    from hint.agents.fast.monitor.history import ProprioWindow
    cfg = load_peg_vlm()
    cfg["agents"]["fast"]["use_force"] = True
    monitor = VLMMonitor(cfg, model=Model())
    pose = state(.007)
    effort = [-1.04] * 14
    rows = [pose + effort, pose + [99.] * 14, pose + effort]
    snapshot = ProprioWindow.from_request(rows, elapsed=.2, fps=30, use_force=True)
    assert np.allclose(snapshot.effort, effort)
    def step(i, width):
        return monitor.predict(IMAGES, state(width), instruction="pick up the peg",
                               placing=False, now=i/10, low_dim_window=window(state(width) + effort))
    for i in range(2):
        assert not step(i, .065).complete
    for i in range(2, 4):
        assert not step(i, .007).complete
    assert step(4, .007).complete
    monitor.reset()
    for i in range(10):
        assert not step(i, .08 if i < 2 else .001).complete


def test_deployment_window_selects_insertion_wrist_without_advancing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hint.serving.monitor import pattern_response
    from hint.core.contracts import Event

    model = Model()
    cfg = load_peg_vlm()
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
    monitor = VLMMonitor(load_peg_vlm(), model=Model())
    for i in range(40):
        width = .06 if i == 25 else .007
        out = monitor.predict(IMAGES, state(width, i/50), placing=True,
                              instruction="place peg to the hole", now=i/10)
        assert not out.complete


def test_replay_metrics_distinguish_transport_from_dexterity():
    import json
    from scripts.eval_vlm_router import summarize
    rows = []
    for i, expected in enumerate(("global", "global", "right_wrist", "right_wrist")):
        rows.append(dict(episode=1, frame=i, gt_stage=6 if i < 2 else 5, gt_camera=expected,
                         action=1, gt_action=1, generic=False, gt_progress=.5, ms=60,
                         raw="global", pattern=expected, monitor="global" if i<3 else "right_wrist",
                         raw_progress=.5, monitor_progress=np.float64(.5)))
    stats = summarize(rows, 30)
    assert json.loads(json.dumps(stats))["monitor"]["progress_regressions"] == 0
    assert stats["transport_frames"] == stats["dexterity_frames"] == 2
    assert stats["monitor"]["transport_camera_accuracy"] == 1
    assert stats["monitor"]["dexterity_camera_accuracy"] == .5
    assert stats["monitor"]["wrist_precision"] == 1
    assert stats["monitor"]["wrist_recall"] == .5


@pytest.mark.parametrize("hz", [5, 10])
def test_boundary_uses_motion_even_when_visual_estimate_is_wrong(hz):
    window = DeployWindow()
    class Score(Model):
        def score_choices(self, frames, questions):
            self.questions = questions
            return [1., 0., 0.], [1.] + [0.] * 9

    model = Score()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=model)

    def pick(i, width, angle=1.):
        return monitor.predict(IMAGES, state(width, angle), instruction="pick up fruit",
                               now=i / hz, placing=False, low_dim_window=window(state(width, angle)))
    assert pick(-1, 0.).camera == "global"
    assert pick(0, .08).camera == "global"
    assert pick(1, .08).camera == "left_wrist"
    assert not pick(2, .07, .9).complete
    assert not pick(3, .07, .85).complete
    assert pick(4, .07, .8).complete
    assert all("typical duration" not in q and "Elapsed" not in q for q, _ in model.questions)


def test_stall_and_bad_state_cannot_advance_despite_high_visual_score():
    class Score(Model):
        def score_choices(self, frames, questions):
            return [1., 0., 0.], [0.] * 9 + [1.]

    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Score())
    for i in range(101):
        pose = state() if i < 90 else [np.nan] * 14
        out = monitor.predict(IMAGES, pose, now=i/5, placing=False, instruction="pick up fruit")
        assert not out.complete and out.progress == 0.
        assert out.camera == "global"


def test_reopen_between_monitor_updates_requires_sustained_dense_evidence():
    def place(samples):
        monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
        def update(i, width, window=None):
            return monitor.predict(IMAGES, state(width), now=i/5, placing=True,
                                   instruction="place fruit", low_dim_window=window)
        update(0, .05)
        update(1, .05)
        window = [state(.09)] * samples + [state(.0)] * 2
        assert not update(2, .0, window).complete
        return update(3, .0).complete
    assert not place(1)
    assert place(4)


def test_jaw_moving_alone_cannot_count_as_an_unloaded_grasp():
    window = DeployWindow()
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    monitor.predict(IMAGES, state(), now=-.1, placing=False, instruction="pick up fruit",
                    low_dim_window=window(state()))
    for i in range(30):
        pose = state(.08 if i < 3 else .05)
        out = monitor.predict(IMAGES, pose, now=i/10, placing=False, instruction="pick up fruit",
                              low_dim_window=window(pose))
        assert not out.complete


def test_empty_grasp_requests_recovery_once_and_can_retry():
    window = DeployWindow()
    from hint.core.contracts import Event
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    def step(i, width, shoulder=1.):
        return monitor.predict(IMAGES, state(width, shoulder), now=i/10,
                               instruction="pick up fruit", placing=False,
                               low_dim_window=window(state(width, shoulder)))
    step(-1, 0.)
    step(0, .08)
    step(1, .08)
    assert step(2, .0).event == Event.CONTINUE
    failed = step(3, .0)
    assert failed.event == Event.EXECUTION_FAILED and failed.camera == "global"
    assert not failed.complete and failed.progress == 0.
    assert step(4, .0).event == Event.CONTINUE
    step(5, .08)
    step(6, .08)
    step(7, .06, .9)
    assert not step(8, .06, .9).complete
    assert step(9, .06, .8).complete


def test_boundary_metrics_distinguish_same_camera_action_from_view():
    from scripts.eval_vlm_router import boundary_metrics
    # The switch back to global coincides with an action change.
    rows = [dict(episode=1, frame=i*3, gt_action=a, action=b, gt_camera=c, monitor=d)
            for i, (a,b,c,d) in enumerate([
                (0,0,"global","global"), (0,0,"left_wrist","global"),
                (0,0,"left_wrist","left_wrist"), (1,1,"global","global"),
                (2,1,"global","global"), (2,2,"global","global"),
                (2,3,"global","global")])]
    stats = boundary_metrics(rows, 30)
    assert stats["action"]["matched"] == stats["action"]["predicted"] == 2
    assert stats["action"]["mae_ms"] == 50
    assert stats["view"]["matched"] == stats["view"]["reference"] == 1
    assert stats["view"]["signed_delay_ms"] == 100
    rows[2]["monitor"] = "right_wrist"
    assert boundary_metrics(rows, 30)["view"]["missed"] == 1


def test_parked_open_hand_does_not_start_a_grasp():
    monitor = VLMMonitor(load_reasoning_config(CONFIG), model=Model())
    window = DeployWindow()
    for i in range(12):
        pose = state(.05 if i >= 10 else 0.)
        pose[13] = .062
        out = monitor.predict(IMAGES, pose, instruction="pick up the tomato", placing=False,
                              low_dim_window=window(pose), now=i/10)
        assert out.camera == ("left_wrist" if i == 11 else "global")
        assert not out.complete


def test_basket_uses_reset_box_as_sam_prompt(monkeypatch):
    from hint.agents.fast.tracking.manager import TrackingManager
    from hint.core.routing import TRANSPORT_CONTACT_STAGE
    cfg = load_reasoning_config(CONFIG)
    assert cfg["subtask"]["pass_to_policy"]
    cfg["tracker"]["backend"] = "bbox_mask"
    manager = TrackingManager(cfg)
    box = [10, 20, 210, 220]
    task = TaskState(task_name="fruit_vegetable", target_placement_id=2,
                     placements=[PlacementCandidate(2, box, "pink_basket")])
    silhouette = np.zeros((480, 640), bool)
    silhouette[40:200, 30:190] = True
    silhouette[40:60, 30:60] = False

    def segment(**kwargs):
        assert list(kwargs["bbox_xyxy"]) == box
        return silhouette, (30, 40, 190, 200)

    monkeypatch.setattr(manager.backend, "init_from_bbox", segment)
    assert manager.ground_camera(camera="global", image=IMAGES["global"], prompt="the pink basket",
                                 frame_idx=0, stage_name=TRANSPORT_CONTACT_STAGE, task_state=task)
    assert manager.states["global"].metadata["grounding_source"] == "known_task_seed"
    manager.update_existing(IMAGES, active_cameras=["global"])
    assert np.array_equal(manager.valid_mask("global"), silhouette)


def test_wrist_can_initialize_on_render_before_reason_and_recover(monkeypatch, tmp_path):
    from hint.runtime import pipeline, session_state
    config = load_reasoning_config(CONFIG)
    config["tracker"]["backend"] = "bbox_mask"
    path = tmp_path/"config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("REASONING_AGENT_CONFIG", str(path))
    monkeypatch.setattr(pipeline, "_runtime", pipeline._Runtime())
    monkeypatch.setattr(pipeline, "_save_stage_outputs", lambda *a, **kw: None)
    monkeypatch.setattr("hint.agents.fast.monitor.vlm_monitor.get_vlm_backend", lambda *a, **kw: Model())
    monkeypatch.setattr("hint.agents.fast.tracking.manager.resolve_grounding_selection",
                        lambda **kw: pytest.fail("render called the slow grounder"))
    runtime = pipeline.get_runtime()
    runtime.ensure_loaded()
    manager = runtime.tracker_manager
    calls = []

    class Backend:
        name = "sam2_memory"
        def init_from_bbox(self, **kwargs):
            calls.append(kwargs["point_xy"])
            mask = np.zeros((480,640), bool)
            mask[150:350, 200:400] = True
            return mask, (200,150,400,350)

        def update(self, **kwargs):
            return None, None

    manager.backend = Backend()
    session_state.clear_task_state()
    session_state.set_task_state(TaskState(
        task_name="fruit_vegetable", target_labels=["apple"], target_placements=["pink_basket"],
        target_block_id=1, target_placement_id=2, blocks=[TargetObject(1,[1,1,50,50],label="apple")],
        placements=[PlacementCandidate(2,[10,10,100,100],"pink_basket")]))
    try:
        from dataclasses import replace
        update = runtime.fast_agent.monitor.update
        monkeypatch.setattr(runtime.fast_agent.monitor, "update", lambda s: update(replace(s, now=i/10)))
        for i, width in enumerate((0., .08, .08, .08)):
            kw = dict(frames=MultiCameraFrame(IMAGES), robot_state=state(width))
            pattern = pipeline.run_pattern_update(**kw)
            if i >= 2:
                assert pattern.output_cameras == ("left_wrist",)
                rendered = pipeline.run_render_update(**kw)
                assert rendered.tracker_valid["left_wrist"]
                assert not rendered.metadata["needs_reasoning"]
        assert len(calls) == 2
        # A second loss on the same observation must ask for recovery.
        assert pipeline.run_render_update(**kw).metadata["needs_reasoning"]
        assert len(calls) == 2
    finally:
        session_state.clear_task_state()


def test_classify_only_merges_attached_leaf_detections():
    from hint.agents.slow.semantic_grounder.robust import merge_host_part_detections

    rule = load_reasoning_config(CONFIG)["grounding"]["merge_host_parts"]
    objects = [
        TargetObject(0, [465, 290, 562, 388], label="radish", category="vegetable"),
        TargetObject(1, [530, 260, 594, 312], label="lettuce", category="vegetable"),
        TargetObject(2, [100, 200, 200, 300], label="lettuce", category="vegetable"),
    ]
    merged = merge_host_part_detections(blocks=objects, **rule)
    assert [obj.label for obj in merged] == ["radish", "lettuce"]
    assert merged[0].bbox_xyxy == [465, 260, 594, 388]


def test_same_frame_after_reason_preserves_initial_mask():
    from hint.agents.fast.tracking.sam2_memory import SAM2MemoryTrackerBackend
    from hint.agents.fast.tracking.state import CameraTrackerState

    backend = SAM2MemoryTrackerBackend.__new__(SAM2MemoryTrackerBackend)
    img = IMAGES["left_wrist"]
    state = CameraTrackerState("left_wrist", valid=True, mask=np.ones((480, 640), bool),
                               bbox_xyxy=(0, 0, 640, 480))
    backend._states = {state.camera: {"_seed_rgb":img.tobytes()}}
    mask, box = backend.update(image=img.copy(), state=state)
    assert mask is state.mask and box == state.bbox_xyxy
    assert "_seed_rgb" not in backend._states[state.camera]
