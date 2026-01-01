import numpy as np
import importlib

import vision_engine as ve
from vision_engine import IronVision


def test_imports_and_safe_init():
    # Simulate missing mediapipe
    original_mp = getattr(ve, 'mp', None)
    ve.mp = None
    inst = IronVision()
    assert getattr(inst, 'api', None) is None
    # restore
    ve.mp = original_mp


def test_get_coaching_feedback():
    v = IronVision()
    # simple checks
    assert v.get_coaching_feedback('Squat', 120) == 'Go Deeper!'
    assert v.get_coaching_feedback('Squat', 85) == 'Perfect Depth!'
    assert v.get_coaching_feedback('Pushup', 115) == 'Lower your chest!'
    assert v.get_coaching_feedback('Pushup', 80) == 'Good Form'
    assert v.get_coaching_feedback('Unknown', 50) == 'Good Form'


class DummyFrame:
    def __init__(self, arr):
        self._arr = arr

    def to_ndarray(self, format='bgr24'):
        return self._arr


def test_process_frame_returns_frame_when_mp_missing():
    # ensure function is safe when mediapipe not available
    original_mp = getattr(ve, 'mp', None)
    ve.mp = None
    inst = IronVision()
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    frame = DummyFrame(arr)
    out = inst.process_frame(frame)
    assert isinstance(out, np.ndarray)
    assert out.shape == arr.shape
    ve.mp = original_mp
