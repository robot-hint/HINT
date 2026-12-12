"""The HINT receiver accepts the deploy client's single msgpack contract."""
import importlib.util
from pathlib import Path
import sys
import threading
from unittest.mock import Mock

import numpy as np
from openpi_client import msgpack_numpy
from websockets.exceptions import ConnectionClosedOK

path = Path(__file__).resolve().parents[1] / 'policy/pi/agent_policy/server_hint_piper.py'
spec = importlib.util.spec_from_file_location('hint_policy_server_contract', path)
server = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = server
spec.loader.exec_module(server)


def observation():
    return {
        **{key: np.full(server.IMAGE_SHAPE, i, dtype=np.uint8) for i, key in enumerate(server.IMAGE_KEYS)},
        'observation/state': np.arange(14, dtype=np.float32),
        'prompt': 'Sort fruits into the pink basket and vegetables into the blue basket.',
        'semantic_grounding': {'global': {'valid': False}},
    }


def test_valid_observation_is_not_resized_or_repacked():
    obs = observation()
    result = server._policy_observation(obs)
    for key in (*server.IMAGE_KEYS, 'observation/state', 'semantic_grounding'):
        assert result[key] is obs[key]
    assert result['prompt'] == obs['prompt']


def test_image_shape_and_dtype_are_left_unchanged():
    obs = observation()
    obs['observation/global'] = np.zeros((480, 640, 3), dtype=np.uint8)
    result = server._policy_observation(obs)
    assert result['observation/global'].shape == (480, 640, 3)
    assert result['observation/global'] is obs['observation/global']


def test_msgpack_request_and_full_action_response():
    obs = observation()
    actions = np.arange(700, dtype=np.float32).reshape(50, 14)
    policy = Mock()
    policy.infer.return_value = {'actions': actions}
    ws = Mock()
    ws.recv.side_effect = [msgpack_numpy.packb(obs), ConnectionClosedOK(None, None)]
    metadata = {'action_dim': 14, 'action_horizon': 50}
    server.handle_connection(ws, policy=policy, metadata=metadata, infer_lock=threading.Lock())
    received = policy.infer.call_args.args[0]
    for key in (*server.IMAGE_KEYS, 'observation/state'):
        np.testing.assert_array_equal(received[key], obs[key])
    assert received['prompt'] == obs['prompt']
    assert received['semantic_grounding'] == obs['semantic_grounding']
    assert msgpack_numpy.unpackb(ws.send.call_args_list[0].args[0]) == metadata
    response = msgpack_numpy.unpackb(ws.send.call_args_list[1].args[0])
    assert set(response) == {'actions'}
    np.testing.assert_array_equal(response['actions'], actions)


def test_missing_image_returns_error_without_inference():
    obs = observation()
    del obs['observation/global']
    ws, policy = Mock(), Mock()
    ws.recv.return_value = msgpack_numpy.packb(obs)
    server.handle_connection(ws, policy=policy, metadata={}, infer_lock=threading.Lock())
    policy.infer.assert_not_called()
    assert isinstance(ws.send.call_args.args[0], str)
    assert 'observation/global' in ws.send.call_args.args[0]
