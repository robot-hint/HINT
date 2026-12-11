"""Tracking precision and synchronization stay identical across split endpoints."""
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from hint.runtime.inference_context import tracking_inference


@pytest.mark.parametrize('cuda,synchronize', [(False, False), (False, True), (True, False), (True, True)])
def test_tracking_context_order(cuda, synchronize):
    events = []
    @contextmanager
    def inference():
        events.append('inference_enter')
        yield
        events.append('inference_exit')
    @contextmanager
    def autocast(device, dtype):
        assert device == 'cuda'
        events.append('autocast_enter')
        yield
        events.append('autocast_exit')
    with patch('torch.cuda.is_available', return_value=cuda), \
         patch('torch.inference_mode', inference), \
         patch('torch.autocast', autocast), \
         patch('torch.cuda.synchronize', side_effect=lambda: events.append('sync')):
        with tracking_inference(synchronize=synchronize):
            events.append('work')
    expected = ['inference_enter'] + (['autocast_enter'] if cuda else [])
    expected += ['work'] + (['autocast_exit'] if cuda else [])
    expected += ['sync'] if cuda and synchronize else []
    assert events == expected + ['inference_exit']
