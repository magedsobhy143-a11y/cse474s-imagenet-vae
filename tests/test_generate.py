"""Fast CPU tests for src/generate.py (synthetic data, no real images)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as gen
from vae import VAE


def fake_codes(dim=16, per_class=40):
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(gen.NUM_CLASSES), per_class)
    codes = rng.normal(size=(len(labels), dim)) + labels[:, None]
    return codes, labels


def test_gaussian_recovers_mean():
    x = np.random.default_rng(0).normal(3.0, 2.0, size=(5000, 4))
    mean, chol = gen.fit_gaussian(x, shrink=False)
    z = gen.sample_gaussian(mean, chol, 20000, torch.Generator().manual_seed(0))
    assert torch.allclose(z.mean(0), torch.full((4,), 3.0), atol=0.1)
    assert torch.allclose(z.std(0), torch.full((4,), 2.0), atol=0.1)


def test_shrinkage_works_with_fewer_samples_than_dims():
    x = np.random.default_rng(0).normal(size=(20, 64))
    _, chol = gen.fit_gaussian(x, shrink=True)
    assert torch.isfinite(chol).all()


def test_subset_fit_ignores_other_rows():
    codes, labels = fake_codes()
    subset = np.arange(0, len(labels), 2)
    changed = codes.copy()
    changed[1::2] += 1000.0  # rows outside the subset
    a = gen.fit_class_gaussians(codes, labels, subset)
    b = gen.fit_class_gaussians(changed, labels, subset)
    assert all(torch.equal(m1, m2) for (m1, _), (m2, _) in zip(a, b))


def test_class_sampling_is_balanced_and_reproducible():
    codes, labels = fake_codes()
    g = gen.fit_class_gaussians(codes, labels)
    z1, y1 = gen.sample_classes(g, 5, seed=1)
    z2, _ = gen.sample_classes(g, 5, seed=1)
    assert torch.equal(z1, z2)
    assert torch.bincount(y1).tolist() == [5] * gen.NUM_CLASSES


def test_decode_shape_and_range():
    images = gen.decode(VAE(latent=16), torch.randn(7, 16), bs=3)
    assert images.shape == (7, 3, 64, 64)
    assert 0 <= images.min() and images.max() <= 1
    assert gen.to_uint8_nhwc(images).shape == (7, 64, 64, 3)
