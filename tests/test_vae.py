import os
import sys

import torch

here = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(here, "..", "src"))
from vae import VAE, vae_loss


def test_shapes_and_range():
    m = VAE(32)
    x = torch.rand(5, 3, 64, 64)
    xhat, mu, logvar = m(x)
    assert xhat.shape == x.shape
    assert mu.shape == (5, 32)
    assert logvar.shape == (5, 32)
    assert xhat.min() >= 0 and xhat.max() <= 1


def test_kl_is_zero_for_standard_normal():
    x = torch.rand(4, 3, 64, 64)
    mu = torch.zeros(4, 16)
    logvar = torch.zeros(4, 16)
    _, _, kl = vae_loss(x, x, mu, logvar, 1.0)
    assert abs(kl.item()) < 1e-6


def test_loss_is_recon_plus_beta_kl():
    x = torch.rand(4, 3, 64, 64)
    xhat = torch.rand_like(x)
    mu = torch.randn(4, 8)
    logvar = torch.randn(4, 8)
    loss, r, k = vae_loss(x, xhat, mu, logvar, 2.0)
    assert torch.allclose(loss, r + 2.0 * k)


def test_gradient_reaches_encoder():
    m = VAE(16)
    x = torch.rand(4, 3, 64, 64)
    xhat, mu, logvar = m(x)
    loss, _, _ = vae_loss(x, xhat, mu, logvar, 1.0)
    loss.backward()
    g = m.encoder.fc_mu.weight.grad
    assert g is not None and g.abs().sum() > 0
