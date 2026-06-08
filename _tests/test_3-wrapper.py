"""
Tests for mlex_lightly/wrapper.py

Patches task_model internals so no checkpoint or GPU is needed.
"""
import numpy as np
import pytest
import torch

from mlex_lightly.wrapper import LightlySegWrapper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wrapper(h=12, w=12, num_classes=2):
    """Return a LightlySegWrapper with a fake task_model already loaded."""
    wrapper = LightlySegWrapper()
    wrapper.device = torch.device("cpu")
    wrapper.image_size = (h, w)
    wrapper.image_normalize = {
        "mean": [0.485, 0.456, 0.406],
        "std":  [0.229, 0.224, 0.225],
    }

    # Fake task_model that returns constant logits
    class _FakeTaskModel:
        def _forward_logits(self, tensor):
            # tensor: (1, 3, H', W') — return (1, num_classes+1, H', W')
            b, c, h, w = tensor.shape
            return torch.zeros(b, num_classes + 1, h, w)

        # Maps internal argmax index -> class id (identity here)
        internal_class_to_class = torch.arange(num_classes + 1)

    wrapper.task_model = _FakeTaskModel()
    return wrapper


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_predict_output_shape():
    wrapper = _make_wrapper(h=12, w=12)
    img = np.zeros((12, 12, 3), dtype=np.uint8)
    result = wrapper.predict(None, img)
    assert result.shape == (12, 12)


def test_predict_output_dtype():
    wrapper = _make_wrapper()
    img = np.zeros((12, 12, 3), dtype=np.uint8)
    result = wrapper.predict(None, img)
    assert result.dtype == np.int32


def test_predict_restores_original_resolution():
    """Output must match input H×W even if model internally resizes."""
    wrapper = _make_wrapper(h=32, w=32)
    img = np.zeros((20, 30, 3), dtype=np.uint8)   # non-square, different from model size
    result = wrapper.predict(None, img)
    assert result.shape == (20, 30)


def test_predict_raises_on_wrong_ndim():
    wrapper = _make_wrapper()
    with pytest.raises(ValueError, match="Expected \\(H, W, 3\\)"):
        wrapper.predict(None, np.zeros((12, 12), dtype=np.uint8))


def test_predict_raises_on_wrong_channels():
    wrapper = _make_wrapper()
    with pytest.raises(ValueError, match="Expected \\(H, W, 3\\)"):
        wrapper.predict(None, np.zeros((12, 12, 1), dtype=np.uint8))


def test_predict_raises_on_non_array():
    wrapper = _make_wrapper()
    with pytest.raises(ValueError, match="Expected numpy array"):
        wrapper.predict(None, [[1, 2, 3]])


def test_load_context_raises_on_missing_checkpoint(tmp_path):
    """load_context must raise FileNotFoundError when checkpoint is absent."""
    wrapper = LightlySegWrapper()

    class _FakeContext:
        artifacts = {"checkpoint": str(tmp_path / "nonexistent.pt")}

    with pytest.raises(FileNotFoundError):
        wrapper.load_context(_FakeContext())


def test_load_context_skips_when_no_context():
    """load_context with None must not raise (e.g. during object construction)."""
    wrapper = LightlySegWrapper()
    wrapper.load_context(None)   # should not raise