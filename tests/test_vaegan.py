"""Lightweight tests for Member 5 VAE-GAN components."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from discriminator import Discriminator
from vae import VAE, vae_loss


def test_discriminator_output_shape():
    model = Discriminator()
    output = model(torch.rand(2, 3, 64, 64))
    assert output.shape == (2,)


def test_vae_gan_loss_is_finite():
    model = VAE(latent=16)
    x = torch.rand(2, 3, 64, 64)
    xhat, mu, logvar = model(x)
    total, recon, kl = vae_loss(x, xhat, mu, logvar, beta=1.0)
    generator = total + 10.0 * torch.rand(())
    assert torch.isfinite(generator)
    assert recon.item() >= 0
    assert kl.item() >= 0
