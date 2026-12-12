from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from hint.core.config_loader import load_reasoning_config
from hint.core.contracts import Event, GroundingSnapshot, IntentProposal
from hint.core.routing import StageClassifierOutput
from hint.core.task_types import TaskState, TargetObject
from hint.agents.fast.event_policy import EventPolicy
from hint.agents.fast.monitor.vlm_monitor import VLMStagePredictor
from hint.agents.fast.router.runtime.manipulation_pattern_router import ManipulationPatternRouter
from hint.agents.slow.agent import SlowAgent
from hint.tools.vlm import backend
from hint.tools.vlm.prompt import run_vlm_prompt
from hint.runtime import session_state


def test_hosted_model_sends_images_and_uses_deployment_model_name():
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            body = json.dumps({'choices': [{'message': {'content': 'apple'}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.handle_request)
        thread.start()
        model = backend.ChatCompletionsModel(f'http://127.0.0.1:{server.server_port}/v1',
                                            'deployment-astra', api_key_env='', minimum_completion_tokens=100)
        result = model.generate([Image.new('RGB', (16, 16))], 'Identify.', max_new_tokens=8)
        thread.join(timeout=5)
    assert result == 'apple'
    path, payload = received[0]
    assert path == '/v1/chat/completions'
    assert payload['model'] == 'deployment-astra'
    assert payload['max_completion_tokens'] == 100
    assert payload['messages'][0]['content'][0]['image_url']['url'].startswith('data:image/png;base64,')


def test_grounding_uses_injected_model_without_loading_qwen():
    model = Mock()
    model.generate.return_value = '[{"bbox_2d": [100, 200, 500, 600]}]'
    with backend.use_vlm_backend(model):
        result = run_vlm_prompt(Image.new('RGB', (100, 100)), 'Locate apple', output='bbox')
    assert result.bbox == (10, 20, 50, 60)
    assert model.generate.call_count == 1


def test_slow_and_fast_models_are_independently_configured(monkeypatch):
    built = []
    def build(settings):
        model = Mock(name=settings['model'])
        built.append(model)
        return model
    monkeypatch.setattr(backend, '_models', {})
    monkeypatch.setattr(backend, 'build_vlm', build)
    config = {'agents': {'slow': {'model': {'model': 'astra'}}, 'fast': {'model': {'model': 'qwen-2b'}}}}
    slow = backend.get_vlm_backend(config, role='slow')
    fast = backend.get_vlm_backend(config, role='fast')
    assert slow is not fast
    assert backend.get_vlm_backend(config, role='slow') is slow
    assert len(built) == 2


def test_compact_vlm_routes_one_camera_and_progress():
    config = load_reasoning_config('configs/inference/classify_slow_qwen_fast_vlm_remote.yaml')
    config['stage_aware']['progress_gate'] = False
    model = Mock()
    model.generate.return_value = '1 0.40'
    predictor = VLMStagePredictor(config, model=model)
    images = {'global': Image.new('RGB', (8, 8)), 'left_wrist': Image.new('RGB', (8, 8)),
              'right_wrist': Image.new('RGB', (8, 8))}
    prediction = predictor.predict(
        images, [0] * 14, instruction='pick up the apple', active_target='apple', stage_id=1)
    output = StageClassifierOutput.from_payload(prediction.to_payload(), default_stage='free_move')
    decision = ManipulationPatternRouter(config).decide(output)
    assert decision.route.cameras == ('left_wrist',)
    assert prediction.progress == pytest.approx(0.40)
    assert prediction.stage_id == 1
    assert prediction.event == 'continue'
    prompt = model.generate.call_args.args[1]
    assert 'apple' in prompt
    assert '0=global' in prompt and '2=right_wrist' in prompt
    assert model.generate.call_args.kwargs['max_new_tokens'] == 16
    predictor.reset()
    assert predictor.previous is None


def test_compact_vlm_marks_subtask_complete_at_threshold():
    config = load_reasoning_config('configs/inference/classify_slow_qwen_fast_vlm_remote.yaml')
    model = Mock()
    model.generate.return_value = '0 0.95'
    prediction = VLMStagePredictor(config, model=model).predict(
        {'global': Image.new('RGB', (8, 8))}, [], instruction='place the apple')
    assert prediction.cameras == ('global',)
    assert prediction.event == 'subtask_completed'


def test_compact_vlm_rejects_unavailable_camera():
    config = load_reasoning_config('configs/inference/classify_slow_qwen_fast_vlm_remote.yaml')
    model = Mock()
    model.generate.return_value = '2 0.10'
    with pytest.raises(ValueError, match='unavailable cameras'):
        VLMStagePredictor(config, model=model).predict({'global': Image.new('RGB', (8, 8))}, [])


def test_spatial_loss_does_not_request_semantic_replanning():
    policy = EventPolicy()
    assert policy.decide(grounding_lost=True) == Event.GROUNDING_LOST
    assert policy.decide(stage_changed=True) == Event.VIEW_CHANGED
    assert policy.decide(execution_failed=True, grounding_lost=True) == Event.EXECUTION_FAILED


def test_slow_prompt_is_cached_between_events(monkeypatch):
    from hint.agents.slow.task_manager import manager
    config = load_reasoning_config('configs/data/classify_slow_qwen_fast_router_remote.yaml')
    config['vlm']['generate_prompt'] = True
    generate = Mock(return_value='the apple')
    monkeypatch.setattr(manager, 'resolve_target_phrase', generate)
    agent = SlowAgent(config, model=Mock())
    decision = ManipulationPatternRouter(config).decide(StageClassifierOutput('free_move', stage_id=1))
    args = dict(decision=decision, images={}, task_state=TaskState())
    agent.target_phrase(**args)
    agent.target_phrase(**args)
    assert generate.call_count == 1
    agent.target_phrase(**args, event=Event.EXECUTION_FAILED)
    assert generate.call_count == 2


def test_session_rejects_stale_grounding_and_semantic_results():
    session_state.clear_task_state()
    state = TaskState(target_labels=['apple'], blocks=[TargetObject(0, [0, 0, 1, 1])])
    session_state.set_task_state(state)
    intent = session_state.commit_intent(state, instruction='pick', target='apple')
    episode, version = session_state.session_identity()
    snapshot = GroundingSnapshot(episode, intent.version, 10, {}, {})
    assert session_state.commit_grounding(snapshot)
    assert not session_state.commit_grounding(replace(snapshot, frame_id=9))
    session_state.commit_intent(state, instruction='place', target='basket')
    assert not session_state.commit_grounding(snapshot)
    proposal = IntentProposal(0, 0, None, 'pick', 'apple')
    assert not session_state.commit_proposal(proposal, expected_episode=episode, expected_version=version)
    session_state.clear_task_state()
    assert not session_state.commit_grounding(snapshot)


def test_semantic_revision_does_not_mutate_state_before_commit():
    config = load_reasoning_config('configs/data/classify_slow_qwen_fast_router_remote.yaml')
    model = Mock()
    model.generate.return_value = json.dumps(dict(subtask_index=1, target_id=None, placement_id=None,
                                                  instruction='', target=''))
    state = TaskState(target_labels=['apple'])
    proposal = SlowAgent(config, model=model).revise(images={}, task_state=state, event=Event.SUBTASK_COMPLETED)
    assert state.progress_idx == 0
    assert proposal.subtask_index == 1


def test_fast_completion_event_is_edge_triggered_and_resettable():
    from hint.agents.fast.agent import FastAgent
    config = load_reasoning_config('configs/data/classify_slow_qwen_fast_router_remote.yaml')
    agent = FastAgent(config)
    output = StageClassifierOutput.from_payload(
        {'stage_id': 1, 'event': 'subtask_completed'}, default_stage='free_move')
    assert agent.observe(output).event == Event.SUBTASK_COMPLETED
    assert agent.observe(output).event == Event.CONTINUE
    agent.reset()
    assert agent.observe(output).event == Event.SUBTASK_COMPLETED


def test_online_vlm_completion_revises_once_without_stage_double_advance(monkeypatch):
    from hint.agents.fast.agent import FastAgent
    from hint.agents.fast.router.runtime.source import PredictStageSource
    from hint.core.routing import MultiCameraFrame
    from hint.core.task_types import TaskContext
    from hint.runtime import pipeline
    from hint.interface.highlighting import MaskRenderConfig
    from hint.tasks import build_subtask_manager
    config = load_reasoning_config('configs/data/classify_slow_qwen_fast_router_remote.yaml')
    fast = FastAgent(config)  # Annotation mode avoids loading a model for this test.
    config['agents'] = {'fast': {'backend': 'vlm'}}
    model = Mock()
    model.generate.return_value = json.dumps(dict(subtask_index=1, target_id=1, placement_id=None,
                                                  instruction='pick up the banana', target='the banana'))
    slow = SlowAgent(config, model=model)
    state = TaskState(task_name='fruit_vegetable', target_labels=['apple', 'banana'],
                      blocks=[TargetObject(0, [1, 1, 10, 10], label='apple'),
                              TargetObject(1, [12, 1, 20, 10], label='banana')],
                      target_block_id=0, task_context=TaskContext('sort fruit'))
    session_state.clear_task_state()
    session_state.set_task_state(state)
    active = pipeline._Runtime(config=config, fast_agent=fast, slow_agent=slow,
                               router=fast.router, tracker_manager=fast.intent_manager.tracking,
                               stage_source=PredictStageSource(fast.router.registry),
                               subtask_manager=build_subtask_manager(config),
                               render_config=MaskRenderConfig.from_config(config))
    monkeypatch.setattr(pipeline, '_runtime', active)
    monkeypatch.setattr(active, 'ensure_loaded', lambda *a: None)
    monkeypatch.setattr(pipeline, '_save_stage_outputs', lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, 'prepare_frame', lambda *a: (1, False))
    monkeypatch.setattr(fast.intent_manager, 'update', lambda **kw: None)
    frame = MultiCameraFrame({'global': Image.new('RGB', (32, 32))})
    for _ in range(2):
        result = pipeline.run_stage_aware_frame_pipeline(
            frames=frame, robot_state=[0] * 14,
            stage_payload={'stage_id': 1, 'event': 'subtask_completed'})
        assert state.progress_idx == 1
        assert result.instruction == 'pick up the banana'
        assert result.metadata['pass_instruction_to_policy'] is True
    assert model.generate.call_count == 1
    session_state.clear_task_state()


def test_policy_instruction_matches_training_stage_text():
    from hint.tasks.operations import format_policy_instruction

    for stage in ('free_move', 'pre_contact'):
        assert format_policy_instruction(
            stage_name=stage, label='apple', placement='pink basket',
        ) == 'pick up the apple'
    for stage in ('dexterous_contact', 'transport_contact'):
        assert format_policy_instruction(
            stage_name=stage, label='apple', placement='pink basket',
        ) == 'place apple to the pink basket'


def test_visual_steering_none_keeps_resize_and_returns_zero_attention():
    from hint.core.runtime_options import injects_attention, injects_highlighting, semantic_intent_injection
    from hint.interface.attention import zero_attention_payload

    assert semantic_intent_injection({"visual_steering_interface": {"mode": "none"}}) == "none"
    assert semantic_intent_injection({
        "visual_steering_interface": {"mode": "none"},
        "task": {"semantic_intent_injection": "both"},
    }) == "none"
    assert semantic_intent_injection({"task": {"semantic_intent_injection": "both"}}) == "both"
    assert injects_highlighting("none") is False
    assert injects_attention("none") is False
    payload = zero_attention_payload((224, 224))
    assert payload["valid"] is False
    assert payload["grid_size"] == [16, 16]
    assert all(value == 0 for row in payload["attention_map"] for value in row)
    from hint.interface.geometry import resolve_model_input_resolution, resolve_output_resolution
    steering = {
        "visual_steering_interface": {
            "policy_input_resolution": [224, 224],
            "agent_output_resolution": [448, 336],
        },
        "task": {"model_input_resolution": [448, 448], "output_resolution": [224, 224]},
    }
    assert resolve_model_input_resolution(steering) == (224, 224)
    assert resolve_output_resolution(steering) == (448, 336)
    assert resolve_model_input_resolution({"task": {"model_input_resolution": [224, 224]}}) == (224, 224)


def test_pass_to_policy_is_independent_of_subtask_scheduling():
    from hint.agents.fast.completion import pass_subtask_to_policy

    assert pass_subtask_to_policy({}) is True
    assert pass_subtask_to_policy({'subtask': {'enabled': True}}) is True
    assert pass_subtask_to_policy({'subtask': {'enabled': True, 'pass_to_policy': False}}) is False
