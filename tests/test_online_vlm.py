"""Online transport and joint reasoning without an external service or GPU."""
import json
from unittest.mock import Mock

from PIL import Image
import pytest
import yaml

from hint.agents.slow.agent import SlowAgent
from hint.core.config_loader import deep_merge_mappings, load_reasoning_config
from hint.core.routing import MultiCameraFrame
from hint.core.task_types import TaskContext
from hint.runtime import pipeline, session_state
from hint.tools.vlm import backend

PEG_ROUTER = "configs/inference/remote/peg_in_hole_slow_qwen_fast_router_remote.yaml"


def load_peg_astra():
    """Peg inference plus the shared Astra slow agent. The combined remote file is not kept."""
    peg = load_reasoning_config(PEG_ROUTER)
    astra = load_reasoning_config("configs/agent/slow/astra.yaml")
    merged = deep_merge_mappings(peg, astra)
    merged["visual_steering_interface"]["agent_output_resolution"] = [224, 224]
    return merged
BOX = [100, 200, 500, 600]


GOAL = "Assemble the pieces according to the visible color marks."
STEPS = [
    dict(subtask="Place the teal piece into the black slot", object_to_pick="teal piece", destination="black slot"),
    dict(subtask="Insert the gold pin into the teal piece", object_to_pick="gold pin", destination="teal hole"),
]


def test_responses_transport(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1/")
    response = {"status": "completed", "output": [
        {"type": "reasoning"},
        {"type": "message", "content": [{"type": "output_text", "text": " apple "}]},
    ]}
    model = backend.build_vlm(load_peg_astra()["agents"]["slow"]["model"])
    post = Mock(return_value=Mock(status_code=200, json=Mock(return_value=response)))
    monkeypatch.setattr(model._session, "post", post)
    assert model.generate([Image.new("RGB", (4, 4))] * 2, "identify", max_new_tokens=8) == "apple"
    assert post.call_args.args[0] == "https://example.invalid/v1/responses"
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert not post.call_args.kwargs["allow_redirects"]
    body = post.call_args.kwargs["json"]
    assert body["model"] == "gpt-6-astra" and body["store"] is False
    assert body["max_output_tokens"] == 512 and body["reasoning"] == {"effort": "low"}
    first, second, text = body["input"][0]["content"]
    assert first == second and first["image_url"].startswith("data:image/jpeg;base64,")
    assert text == {"type": "input_text", "text": "identify"}


@pytest.mark.parametrize("response", [
    {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
    {"status": "completed", "output": []},
])
def test_responses_rejects_unusable_answers(response):
    model = backend.ResponsesModel("https://example.invalid", "other-model", api_key_env="")
    model._post = Mock(return_value=response)
    with pytest.raises(backend.OnlineVLMError):
        model.generate([], "test", max_new_tokens=512)


@pytest.mark.parametrize("status", [307, 429, 503])
def test_online_transport_rejects_redirects_and_errors(status):
    model = backend.ResponsesModel("https://example.invalid", "test", api_key_env="")
    model._session.post = Mock(return_value=Mock(status_code=status, headers={}))
    with pytest.raises(backend.OnlineVLMError, match=f"HTTP {status}"):
        model.generate([], "test", max_new_tokens=64)


@pytest.fixture
def episode(tmp_path, monkeypatch):
    cfg = load_peg_astra()
    cfg["agents"]["slow"]["plan_grounding"] = "separate"
    cfg["stage_source"] = {"mode": "predict"}
    cfg["stage_aware"].update(free_move_grounding_delay_frames=0, progress_gate=False)
    cfg["tracker"]["backend"] = "bbox_mask"
    cfg["agents"]["slow"]["intent_retry_frames"] = 2
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("REASONING_AGENT_CONFIG", str(path))
    model = Mock()
    monkeypatch.setattr(backend, "_models", {})
    monkeypatch.setattr(backend, "build_vlm", lambda settings: model)
    monkeypatch.setattr(pipeline, "_runtime", pipeline._Runtime())
    monkeypatch.setattr(pipeline, "_save_stage_outputs", Mock())
    image = Image.new("RGB", (100, 50))
    def forbid_local_plan(*args, **kwargs):
        pytest.fail("Astra should not use a local task handler or plan")

    monkeypatch.setattr("hint.tasks.get_task_handler", forbid_local_plan)
    monkeypatch.setattr("hint.tasks.registry.get_task_handler", forbid_local_plan)
    monkeypatch.setattr("hint.tasks.operations.plan_next_target", forbid_local_plan)
    model.generate.return_value = json.dumps({"subtasks": STEPS})
    state = SlowAgent(cfg, model=model).initialize(
        image=image, dino_client=None, task_context=TaskContext(GOAL),
    )
    assert model.generate.call_count == 1
    assert model.generate.call_args.args[0] == [image]
    prompt = model.generate.call_args.args[1]
    assert GOAL in prompt and "teal piece" not in prompt and "red rectangular block" not in prompt
    assert state.target_labels == ["teal piece", "gold pin"]
    assert state.target_placements == ["black slot", "teal hole"]
    model.generate.reset_mock()
    model.generate.return_value = json.dumps(BOX)
    session_state.clear_task_state()
    session_state.set_task_state(state)
    frames = MultiCameraFrame({"global": image, "left_wrist": image})
    try:
        yield model, state, dict(frames=frames, robot_state=[0] * 14)
    finally:
        session_state.clear_task_state()


def test_joint_sync_and_split_share_target_and_version(episode):
    model, state, inputs = episode
    step = pipeline.run_stage_aware_frame_pipeline
    first = step(**inputs, stage_id=1)
    assert first.metadata["subtask"] == first.instruction == "pick up the teal piece"
    assert first.prompt == "teal piece" and first.tracker_valid["global"]
    assert pipeline.get_runtime().tracker_manager.states["global"].bbox_xyxy == (10, 10, 50, 30)
    repeat = step(**inputs, stage_id=1)
    pattern = pipeline.run_pattern_update(**inputs, stage_id=2)
    assert pattern.needs_reasoning and model.generate.call_count == 1
    assert not pipeline.run_reasoning_update(**inputs).needs_reasoning
    wrist = pipeline.run_render_update(**inputs)
    assert wrist.tracker_valid["left_wrist"]
    assert wrist.metadata["intent_version"] == repeat.metadata["intent_version"] == first.metadata["intent_version"]
    assert model.generate.call_args.args[1].startswith("Tightly box")
    place = step(**inputs, stage_id=6)
    assert place.prompt == "black slot" and place.instruction == "place teal piece to the black slot"
    model.generate.return_value = json.dumps([PLACE_BOX, INSERT])
    pick = step(**inputs, stage_id=1)
    assert state.progress_idx == 1 and pick.prompt == "gold pin"
    assert pick.instruction == "pick up the gold pin"
    assert pick.metadata["event"] == "subtask_completed"
    assert pipeline.get_runtime().tracker_manager.states["global"].bbox_xyxy == (60, 20, 90, 35)
    context = json.loads(model.generate.call_args.args[1].split("Input: ")[1])
    assert context["target"] == "gold pin" and context["subtask"] == "pick up the gold pin"
    assert context["completed_objects"] == ["teal piece"]
    last = step(**inputs, stage_payload={"stage_id": 6, "event": "subtask_completed"})
    assert state.progress_idx == 2 and not last.instruction
    assert model.generate.call_count == 4


def test_execution_failure_retries_same_model_subtask(episode):
    model, state, inputs = episode
    step = pipeline.run_stage_aware_frame_pipeline
    step(**inputs, stage_id=6)
    retry = step(**inputs, stage_payload={"stage_id": 1, "execution_failed": True})
    assert state.progress_idx == 0 and retry.prompt == "teal piece"
    assert retry.instruction == "pick up the teal piece"
    assert '"execution_failed": true' in model.generate.call_args.args[1]


def test_loss_during_return_to_global_is_not_completion(episode):
    model, state, inputs = episode
    step = pipeline.run_stage_aware_frame_pipeline
    place = step(**inputs, stage_id=6)
    retry = step(**inputs, stage_payload={"stage_id": 1, "event": "grounding_lost"})
    assert retry.metadata["event"] == "grounding_lost" and not retry.metadata["subtask_advanced"]
    assert place.instruction == "place teal piece to the black slot"
    assert state.progress_idx == 0 and retry.instruction == "pick up the teal piece"
    assert retry.prompt == "teal piece"
    assert model.generate.call_args.args[1].startswith("Tightly box")


def test_same_stage_camera_override_only_grounds(episode):
    model, state, inputs = episode
    step = pipeline.run_stage_aware_frame_pipeline
    first = step(**inputs, stage_id=1)
    wrist = step(**inputs, stage_payload={"stage_id": 1, "cameras": ["left_wrist"]})
    assert wrist.metadata["event"] == "view_changed" and wrist.tracker_valid["left_wrist"]
    assert state.progress_idx == 0 and wrist.instruction == first.instruction
    assert model.generate.call_args.args[1].startswith("Tightly box")


def test_transport_failure_waits_before_retry(episode):
    model, _, inputs = episode
    model.generate.side_effect = [backend.OnlineVLMError("timeout"), json.dumps(BOX)]
    step = pipeline.run_stage_aware_frame_pipeline
    assert not step(**inputs, stage_id=1).tracker_valid["global"]
    assert not step(**inputs, stage_id=1).tracker_valid["global"]
    assert model.generate.call_count == 1
    assert step(**inputs, stage_id=1).tracker_valid["global"]


def test_bad_compact_box_retries_with_locked_target(episode):
    model, _, inputs = episode
    model.generate.side_effect = [json.dumps(BOX), "[10,20,5,10]", json.dumps(BOX)]
    step = pipeline.run_stage_aware_frame_pipeline
    step(**inputs, stage_id=1)
    wrist = step(**inputs, stage_id=2)
    assert wrist.prompt == "teal piece" and wrist.tracker_valid["left_wrist"]
    assert '"target": "teal piece"' in model.generate.call_args.args[1]


def test_model_plan_drives_policy_even_before_grounding(episode):
    model, _, inputs = episode
    runtime = pipeline.get_runtime()
    runtime.ensure_loaded()
    runtime.config["stage_aware"]["free_move_grounding_delay_frames"] = 1
    pattern = pipeline.run_pattern_update(**inputs, stage_id=1)
    assert pattern.instruction == "pick up the teal piece"
    assert pattern.metadata["pass_instruction_to_policy"]
    assert pattern.defer_grounding and not pattern.needs_reasoning
    assert pipeline.run_pattern_update(**inputs, stage_id=1).needs_reasoning
    model.generate.assert_not_called()


@pytest.mark.parametrize("steps", [[], [{"subtask": "pick"}], [dict(STEPS[0], destination="")]])
def test_invalid_online_plan_does_not_use_local_defaults(steps):
    model = Mock()
    model.generate.return_value = json.dumps({"subtasks": steps})
    cfg = load_peg_astra()
    cfg["agents"]["slow"]["plan_grounding"] = "separate"
    slow = SlowAgent(cfg, model=model)
    with pytest.raises(backend.OnlineVLMError, match="subtask"):
        slow.initialize(image=Image.new("RGB", (100, 50)), dino_client=None, task_context=TaskContext(GOAL))


@pytest.mark.parametrize("path,task,predict", [
    ("configs/inference/local/classify_slow_astra_fast_router_local.yaml", "classify", True),
    ("configs/data/classify_slow_astra_fast_router.yaml", "classify", False),
    ("configs/data/letter_slow_astra_fast_router.yaml", "letter", False),
    ("configs/data/peg_in_hole_slow_astra_fast_router.yaml", "peg_in_hole", False),
])
def test_astra_router_config_plans_and_grounds_first_pick(path, task, predict):
    from hint.tasks.base import requires_dino

    cfg = load_reasoning_config(path)
    assert cfg["task"]["name"] == ("fruit_vegetable" if task == "classify" else task)
    assert cfg["agents"]["slow"]["model"]["model"] == "gpt-6-astra"
    assert cfg["agents"]["slow"]["plan_grounding"] == "first"
    assert cfg["stage_source"]["mode"] == ("predict" if predict else "annotation")
    if not predict:
        context = cfg["dataset"]["task_context"]
        assert context["source"] == ("jsonl" if task == "peg_in_hole" else "lerobot")
        assert context["required"] and not context["fields"]
    model = Mock()
    model.generate.return_value = json.dumps([BOX, PICK])
    slow = SlowAgent(cfg, model=model)
    assert not requires_dino(cfg)
    image = Image.new("RGB", (100, 50))
    with pytest.raises(ValueError, match="instruction"):
        slow.initialize(image=image, dino_client=None)
    model.generate.assert_not_called()
    state = slow.initialize(image=image, dino_client=None, task_context=TaskContext(GOAL))
    assert state.target_labels == ["teal piece"]
    assert state.target_placements == ["black slot"]
    assert state.metadata["global_seeds"][0]["object_to_pick"]["box"] == BOX
    model.generate.return_value = "invalid"
    with pytest.raises(backend.OnlineVLMError, match="JSON"):
        slow.initialize(image=image, dino_client=None, task_context=TaskContext(GOAL))


def test_missing_key_fails_before_sending_images(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        backend.build_vlm(load_peg_astra()["agents"]["slow"]["model"])


@pytest.mark.parametrize("box", [None, [400, 200, 100, 600], [0, 0, 1000, 1000]])
def test_rejected_box_preserves_model_plan(episode, box):
    model, _, inputs = episode
    model.generate.return_value = json.dumps(box)
    result = pipeline.run_stage_aware_frame_pipeline(**inputs, stage_id=1)
    assert not result.tracker_valid["global"]
    assert result.instruction == "pick up the teal piece"
    assert result.prompt == "teal piece" and model.generate.call_count == 1


def test_classify_preserves_chat_api(monkeypatch):
    monkeypatch.setenv("HINT_SLOW_MODEL", "other-model")
    monkeypatch.setenv("HINT_SLOW_API_KEY", "test-key")
    monkeypatch.setenv("HINT_SLOW_BASE_URL", "https://example.invalid/v1")
    cfg = load_reasoning_config("configs/inference/local/classify_slow_astra_fast_vlm_local.yaml")
    settings = cfg["agents"]["slow"]["model"]
    model = backend.build_vlm(settings)
    assert isinstance(model, backend.ChatCompletionsModel)
    assert model.model == "other-model"
    legacy = dict(settings, backend="chat_completions")
    del legacy["api"]
    assert model == backend.build_vlm(legacy)


PICK = "Place the [teal piece] into the [black slot]"
INSERT = "Insert [gold pin] into [teal hole]"
PLACE_BOX = [600, 400, 900, 700]


def _joint_state(mode, reply, image):
    cfg = load_peg_astra()
    cfg["agents"]["slow"]["plan_grounding"] = mode
    model = Mock()
    model.generate.return_value = json.dumps(reply)
    state = SlowAgent(cfg, model=model).initialize(
        image=image, dino_client=None, task_context=TaskContext(GOAL),
    )
    return state, model


@pytest.mark.parametrize("mode", ["first", "all"])
def test_plan_supplies_first_global_box_across_reset_and_step(episode, mode):
    model, _, inputs = episode
    image = inputs["frames"].images["global"]
    reply = [BOX, PICK, INSERT] if mode == "first" else [[PICK, BOX, PLACE_BOX], [INSERT, BOX, None]]
    state, planner = _joint_state(mode, reply, image)
    session_state.set_task_state(state)
    planner.generate.assert_called_once()
    assert state.target_placements == ["black slot", "teal hole"]
    step = pipeline.run_stage_aware_frame_pipeline
    first = step(**inputs, stage_id=1)
    assert first.instruction == "pick up the teal piece" and first.prompt == "teal piece"
    track = pipeline.get_runtime().tracker_manager.states["global"]
    assert track.bbox_xyxy == (10, 10, 50, 30)
    model.generate.assert_not_called()
    wrist = step(**inputs, stage_id=2)
    assert wrist.tracker_valid["left_wrist"]
    model.generate.assert_called_once()
    place = step(**inputs, stage_id=6)
    assert place.prompt == "black slot"
    assert model.generate.call_count == (2 if mode == "first" else 1)
    if mode == "all":
        assert pipeline.get_runtime().tracker_manager.states["global"].bbox_xyxy == (60, 20, 90, 35)
        model.generate.side_effect = [json.dumps([PLACE_BOX, INSERT]), json.dumps(BOX)]
        assert step(**inputs, stage_id=1).prompt == "gold pin"
        assert model.generate.call_count == 2
        assert pipeline.get_runtime().tracker_manager.states["global"].bbox_xyxy == (60, 20, 90, 35)
        assert step(**inputs, stage_id=6).prompt == "teal hole"
        assert model.generate.call_count == 3


@pytest.mark.parametrize("reason", ["missing", "invalid", "changed", "resized", "failed", "lost"])
def test_plan_grounding_reacquires_on_current_frame(episode, reason):
    model, _, inputs = episode
    image = inputs["frames"].images["global"]
    box = {"missing": None, "invalid": [0, 10, 0, 30], "resized": [0, 0, 10, 40]}.get(reason, BOX)
    state, _ = _joint_state("first", [box, PICK], image)
    session_state.set_task_state(state)
    if reason == "changed":
        image.paste("white", (0, 0, *image.size))
    if reason == "resized":
        inputs["frames"].images["global"] = image.resize((50, 25))
    event = {"failed": "execution_failed", "lost": "grounding_lost"}.get(reason, "continue")
    first = pipeline.run_stage_aware_frame_pipeline(**inputs, stage_payload={"stage_id": 1, "event": event})
    assert first.prompt == "teal piece" and first.tracker_valid["global"]
    model.generate.assert_called_once()


@pytest.mark.parametrize("mode,reply", [
    ("first", [BOX, "No targets"]), ("first", [BOX]), ("all", [[PICK, BOX]]),
    ("all", [["Put [thing] here", BOX, None]]),
])
def test_joint_plan_requires_complete_instructions(mode, reply):
    with pytest.raises(backend.OnlineVLMError):
        _joint_state(mode, reply, Image.new("RGB", (100, 50)))


def test_pick_place_monitor_switches_joint_boxes(episode):
    from hint.agents.fast.monitor.types import MonitorPrediction

    model, _, inputs = episode
    state, _ = _joint_state("all", [[PICK, BOX, PLACE_BOX], [INSERT, BOX, None]],
                            inputs["frames"].images["global"])
    session_state.set_task_state(state)
    runtime = pipeline.get_runtime()
    runtime.ensure_loaded()
    runtime.router = None
    runtime.fast_agent.monitor = Mock()
    runtime.fast_agent.monitor.update.side_effect = [
        MonitorPrediction(cameras=("global",), event=e, progress=0.5)
        for e in ("continue", "subtask_completed", "subtask_completed")
    ]
    step = pipeline.run_stage_aware_frame_pipeline
    model.generate.side_effect = [
        json.dumps([PLACE_BOX, ["wrong name", "left slot"]]), json.dumps([BOX, ["gold pin", "teal hole"]]),
    ]
    for prompt, box in [("teal piece", (10, 10, 50, 30)), ("left slot", (60, 20, 90, 35)),
                        ("gold pin", (10, 10, 50, 30))]:
        assert step(**inputs).prompt == prompt
        assert runtime.tracker_manager.states["global"].bbox_xyxy == box
    assert model.generate.call_count == 2
    contexts = [json.loads(c.args[1].split("Input: ")[1]) for c in model.generate.call_args_list]
    assert [c["target_role"] for c in contexts] == ["destination", "object_to_pick"]
    assert state.progress_idx == 1 and state.target_placements[0] == "left slot"
    assert state.target_labels[0] == "teal piece"
    assert [call.args[0].instruction for call in runtime.fast_agent.monitor.update.call_args_list] == [
        "pick up the teal piece", "pick up the teal piece", "place teal piece to the left slot"
    ]


def test_delayed_switch_is_consumed_once_and_locks_new_target(episode):
    from hint.serving.monitor import pattern_response

    model, state, inputs = episode
    pattern = pipeline.run_pattern_update
    reason = pipeline.run_reasoning_update
    runtime = pipeline.get_runtime()
    runtime.ensure_loaded()
    runtime.config["stage_aware"]["free_move_grounding_delay_frames"] = 1
    pattern(**inputs, stage_id=6)
    switch = pattern(**inputs, stage_id=1)
    assert switch.subtask_advanced and switch.defer_grounding
    assert not switch.needs_reasoning
    for _ in range(2):
        pending = pattern_response(pattern(**inputs, stage_id=1))
        assert pending.needs_reasoning and pending.reasoning_request == "plan_and_ground"
    model.generate.assert_not_called()
    model.generate.return_value = json.dumps([BOX, "Insert [right pin] into [round slot]"])
    result = reason(**inputs)
    assert result.prompt == "right pin" and result.instruction == "pick up the right pin"
    assert result.metadata["intent_version"] == session_state.session_identity()[1]
    assert result.metadata["subtask"] == result.instruction
    assert not result.needs_reasoning and pattern_response(result).reasoning_request is None
    reason(**inputs)
    model.generate.assert_called_once()
    model.generate.return_value = json.dumps(PLACE_BOX)
    for event in ("view_changed", "grounding_lost"):
        change = pattern_response(pattern(**inputs, stage_payload={"stage_id": 2, "event": event}))
        assert change.event == event and change.reasoning_request == "ground"
        locked = reason(**inputs)
        assert locked.prompt == "right pin" and locked.instruction == result.instruction
        assert locked.metadata["intent_version"] == result.metadata["intent_version"]
        assert model.generate.call_args.args[1].startswith("Tightly box")
    assert model.generate.call_count == 3 and state.progress_idx == 1


@pytest.mark.parametrize("answer", [json.dumps([None, INSERT]), "bad json", backend.OnlineVLMError("timeout")])
def test_retry_after_joint_call_only_grounds(episode, answer):
    model, state, inputs = episode
    model.generate.side_effect = [answer, json.dumps(BOX)]
    step = pipeline.run_stage_aware_frame_pipeline
    payload = {"stage_id": 1, "event": "subtask_completed"}
    switched = step(**inputs, stage_payload=payload)
    assert not switched.tracker_valid["global"] and state.progress_idx == 1
    assert switched.instruction == "pick up the gold pin"
    step(**inputs, stage_payload=payload)
    model.generate.assert_called_once()
    retry = step(**inputs, stage_payload=payload)
    assert retry.tracker_valid["global"] and state.progress_idx == 1
    assert model.generate.call_args.args[1].startswith("Tightly box")
    assert retry.instruction == switched.instruction


@pytest.mark.parametrize("task,pair,pick,place,ground,mode", [
    ("classify", ["tomato", "pink basket"], "pick up the tomato",
     "place tomato to the pink basket", "highest back rim", "sam2"),
    ("letter", ["b", "slot 2 of 4"], "pick up the b letter block",
     "place b to the target placement area", "whole letter block", "area_placement"),
    ("peg_in_hole", ["blue peg", "round hole"], "pick up the blue peg",
     "place blue peg to the round hole", "matching hole", "sam2"),
])
def test_task_specific_online_plan(task, pair, pick, place, ground, mode):
    from hint.tasks.operations import online_instruction

    cfg = load_reasoning_config(f"configs/data/{task}_slow_astra_fast_router.yaml")
    model = Mock()
    model.generate.return_value = json.dumps([BOX, pair])
    slow = SlowAgent(cfg, model=model)
    state = slow.initialize(image=Image.new("RGB", (100, 50)), dino_client=None, task_context=TaskContext(GOAL))
    assert ground in model.generate.call_args.args[1]
    assert online_instruction(state, 0, "free_move") == pick
    assert online_instruction(state, 0, "transport_contact") == place
    assert slow.joint.spec.resolve_segment_render_mode(
        state, camera="global", stage_name="transport_contact"
    ) == mode


@pytest.mark.parametrize("host", ["local", "remote"])
def test_astra_classify_monitor_passes_short_instructions_to_policy(host):
    cfg = load_reasoning_config(f"configs/inference/{host}/classify_slow_astra_fast_vlm_{host}.yaml")
    assert cfg["subtask"]["pass_to_policy"]
    assert cfg["agents"]["slow"]["plan_grounding"] == "first"
    assert cfg["agents"]["fast"]["mode"] == "pick_place"
    assert cfg["tracker"]["backend"] == "sam2_memory"


def test_whole_basket_rule_applies_to_reacquisition():
    from hint.agents.slow.semantic_grounder.online_vlm import ground_target
    from hint.tasks.spec import load_task_spec

    ask = Mock(side_effect=[None, BOX])
    rules = load_task_spec("fruit_vegetable").online_vlm["ground"]
    ground_target(Image.new("RGB", (100, 50)), {"target": "pink basket"},
                  ask=ask, max_area=.5, localized=True, rules=rules)
    assert ask.call_count == 2
    assert all("highest back rim" in c.args[1] for c in ask.call_args_list)


@pytest.mark.parametrize("task,fast_flag", [
    ("classify", "use_gripper"), ("letter", "wait_for_retreat"), ("peg_in_hole", "contact_tracking")
])
def test_remote_monitor_dataset_settings(task, fast_flag):
    cfg = load_reasoning_config(f"configs/inference/remote/{task}_slow_astra_fast_vlm_remote.yaml")
    assert cfg["agents"]["fast"][fast_flag]
    assert cfg["agents"]["fast"]["mode"] == "pick_place"
    assert cfg["agents"]["slow"]["model"]["api"] == "responses"
    assert cfg["stage_source"]["predict"] is None
    assert cfg["visual_steering_interface"]["mode"] == "both"
    assert cfg["tracker"]["backend"] == "sam2_memory"


def test_monitor_export_splits_on_reacquisition_view_action_and_loss():
    from hint.dataset_export.monitor import segments

    rows = [
        dict(frame=i * 3, camera=cam, action=a, calls=calls, valid=valid)
        for i, (cam, a, calls, valid) in enumerate([
            ("global", 0, 0, True), ("global", 0, 0, True), ("global", 0, 1, True),
            ("left_wrist", 0, 1, True), ("global", 1, 1, True), ("global", 2, 1, False),
            ("global", 2, 1, True), ("global", 3, 0, True),
        ])
    ]
    record = dict(rows=rows, stop_frame=24, length=30)
    assert list(segments(record)) == [(0, 6), (2, 9), (3, 12), (4, 15), (6, 21), (7, 24)]
    # With no completion signal the last active segment reaches the video end.
    assert list(segments(dict(record, stop_frame=21)))[-1] == (7, 30)
