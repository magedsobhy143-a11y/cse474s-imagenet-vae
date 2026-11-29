import os
import sys

import torch

here = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(here, "..", "src"))
from data import load_t13

NPZ = os.environ.get("T13_NPZ", "/content/t13_subset.npz")


def test_sizes():
    data = load_t13(NPZ, device="cpu")
    assert len(data["train"]) == 11700
    assert len(data["val"]) == 1300
    assert len(data["test"]) == 500


def test_batch_shape_and_range():
    data = load_t13(NPZ, device="cpu")
    x, y = next(data["train"].batches(64, shuffle=True))
    assert x.shape == (64, 3, 64, 64)
    assert x.dtype == torch.float32
    assert x.min() >= 0.0 and x.max() <= 1.0
    assert y.shape == (64,)


def test_batches_cover_every_image():
    data = load_t13(NPZ, device="cpu")
    total = sum(len(y) for _, y in data["val"].batches(100))
    assert total == 1300
