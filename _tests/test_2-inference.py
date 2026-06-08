"""
Tests for mlex_lightly/inference.py

Uses a mock model so no lightly_train or GPU is required.
"""
import numpy as np
import pytest

from mlex_lightly.inference import run_inference


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeDataClient:
    def __init__(self, frames):
        self._frames = frames  # (N, H, W) uint8

    def __getitem__(self, idx):
        return self._frames[idx]

    @property
    def shape(self):
        return self._frames.shape


class _FakeModel:
    """Returns a constant segmentation map (all zeros)."""

    def predict(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        return np.zeros((h, w), dtype=np.int32)


class _FakeSegClient:
    """Records write_block calls for assertions."""

    def __init__(self):
        self.written = {}

    def write_block(self, data, block):
        self.written[block] = data.copy()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_run_inference_full_dataset():
    n, h, w = 3, 12, 12
    frames = np.random.randint(0, 256, (n, h, w), dtype=np.uint8)
    data_client = _FakeDataClient(frames)
    seg_client = _FakeSegClient()

    run_inference(data_client, None, _FakeModel(), seg_client, n_frames=n)

    assert len(seg_client.written) == n
    for idx in range(n):
        block = seg_client.written[(idx, 0, 0)]
        assert block.shape == (1, h, w)


def test_run_inference_selected_indices():
    """selected_indices remaps frame positions correctly."""
    n, h, w = 5, 12, 12
    frames = np.random.randint(0, 256, (n, h, w), dtype=np.uint8)
    data_client = _FakeDataClient(frames)
    seg_client = _FakeSegClient()
    selected_indices = [1, 3]

    run_inference(data_client, selected_indices, _FakeModel(), seg_client, n_frames=2)

    assert len(seg_client.written) == 2
    # blocks are written at positions 0 and 1, not 1 and 3
    assert (0, 0, 0) in seg_client.written
    assert (1, 0, 0) in seg_client.written


def test_run_inference_output_dtype():
    """Result stored in seg_client must be int8."""
    frames = np.random.randint(0, 256, (1, 8, 8), dtype=np.uint8)
    seg_client = _FakeSegClient()

    run_inference(_FakeDataClient(frames), None, _FakeModel(), seg_client, n_frames=1)

    block = seg_client.written[(0, 0, 0)]
    assert block.dtype == np.int8


def test_run_inference_grayscale_input_converted_to_rgb():
    """Grayscale frames (H, W) must be stacked to (H, W, 3) before predict."""
    received_shapes = []

    class _ShapeCapture:
        def predict(self, img):
            received_shapes.append(img.shape)
            return np.zeros(img.shape[:2], dtype=np.int32)

    frames = np.random.randint(0, 256, (1, 8, 8), dtype=np.uint8)
    seg_client = _FakeSegClient()

    run_inference(_FakeDataClient(frames), None, _ShapeCapture(), seg_client, n_frames=1)

    assert received_shapes[0] == (8, 8, 3)
