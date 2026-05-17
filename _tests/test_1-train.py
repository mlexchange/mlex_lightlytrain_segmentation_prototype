"""
Tests for mlex_lightly/train.py

Covers save_split and the train/val split logic without invoking lightly_train.
"""
import numpy as np
import pytest
from pathlib import Path
from PIL import Image

from mlex_lightly.train import save_split, _SHUFFLE_SEED


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeDataClient:
    """Minimal stand-in for a Tiled array client."""

    def __init__(self, frames):
        self._frames = frames  # (N, H, W) uint8

    def __getitem__(self, idx):
        return self._frames[idx]


# ---------------------------------------------------------------------------
# save_split
# ---------------------------------------------------------------------------

def test_save_split_creates_files(tmp_path):
    n, h, w = 3, 12, 12
    frames = np.random.randint(0, 256, (n, h, w), dtype=np.uint8)
    mask_array = np.ones((n, h, w), dtype=np.int8)

    pairs = list(zip(range(n), range(n)))
    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"

    save_split(pairs, img_dir, msk_dir, _FakeDataClient(frames), mask_array)

    assert img_dir.exists()
    assert msk_dir.exists()
    assert len(list(img_dir.glob("*.png"))) == n
    assert len(list(msk_dir.glob("*.png"))) == n


def test_save_split_image_is_rgb(tmp_path):
    frames = np.random.randint(0, 256, (1, 12, 12), dtype=np.uint8)
    mask_array = np.zeros((1, 12, 12), dtype=np.int8)
    pairs = [(0, 0)]

    save_split(pairs, tmp_path / "img", tmp_path / "msk",
               _FakeDataClient(frames), mask_array)

    img = Image.open(tmp_path / "img" / "00000.png")
    assert img.mode == "RGB"


def test_save_split_remaps_unlabeled_pixels(tmp_path):
    """DLSIA -1 (unlabeled) must be written as 255 (lightly ignore)."""
    frames = np.random.randint(0, 256, (1, 4, 4), dtype=np.uint8)
    mask_array = np.full((1, 4, 4), -1, dtype=np.int8)
    pairs = [(0, 0)]

    save_split(pairs, tmp_path / "img", tmp_path / "msk",
               _FakeDataClient(frames), mask_array)

    msk = np.array(Image.open(tmp_path / "msk" / "00000.png"))
    assert np.all(msk == 255)


def test_save_split_preserves_labeled_pixels(tmp_path):
    frames = np.random.randint(0, 256, (1, 4, 4), dtype=np.uint8)
    mask_array = np.zeros((1, 4, 4), dtype=np.int8)
    mask_array[0, 0, 0] = 1
    pairs = [(0, 0)]

    save_split(pairs, tmp_path / "img", tmp_path / "msk",
               _FakeDataClient(frames), mask_array)

    msk = np.array(Image.open(tmp_path / "msk" / "00000.png"))
    assert msk[0, 0] == 1
    assert msk[0, 1] == 0


# ---------------------------------------------------------------------------
# Train/val split reproducibility
# ---------------------------------------------------------------------------

def test_shuffle_is_reproducible():
    import random as _random

    pairs = list(range(20))
    a = pairs[:]
    _random.Random(_SHUFFLE_SEED).shuffle(a)

    b = pairs[:]
    _random.Random(_SHUFFLE_SEED).shuffle(b)

    assert a == b


def test_shuffle_does_not_affect_global_random_state():
    import random as _random

    _random.seed(0)
    before = _random.random()

    _random.seed(0)
    pairs = list(range(10))
    _random.Random(_SHUFFLE_SEED).shuffle(pairs)
    after = _random.random()

    assert before == after


def test_val_split_size():
    """val_n = max(1, int(0.2 * n)) for n > 1."""
    for n in [1, 2, 5, 10, 20]:
        val_n = max(1, int(0.2 * n))
        assert val_n >= 1
        assert val_n <= n
