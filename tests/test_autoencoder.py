import os
import sys
import torch

here = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(here, "..", "src"))

from autoencoder import Autoencoder, autoencoder_loss


def test_encoder_shape():
    model = Autoencoder(latent=256)
    x = torch.rand(5, 3, 64, 64)
    assert model.encode(x).shape == (5, 256)


def test_decoder_shape_and_range():
    model = Autoencoder(latent=256)
    z = torch.randn(5, 256)
    xhat = model.decode(z)

    assert xhat.shape == (5, 3, 64, 64)
    assert xhat.min().item() >= 0
    assert xhat.max().item() <= 1


def test_forward_shape():
    model = Autoencoder(latent=256)
    x = torch.rand(5, 3, 64, 64)
    assert model(x).shape == x.shape


def test_loss():
    x = torch.rand(4, 3, 64, 64)
    xhat = torch.rand_like(x)

    loss = autoencoder_loss(x, xhat)
    expected = ((xhat - x) ** 2).mean()

    assert torch.allclose(loss, expected)


def test_gradient_reaches_encoder_and_decoder():
    model = Autoencoder(latent=256)
    x = torch.rand(4, 3, 64, 64)

    loss = autoencoder_loss(x, model(x))
    loss.backward()

    assert model.encoder.fc.weight.grad is not None
    assert model.decoder.fc.weight.grad is not None

    assert model.encoder.fc.weight.grad.abs().sum() > 0
    assert model.decoder.fc.weight.grad.abs().sum() > 0


def test_deterministic_encoding():
    model = Autoencoder(latent=256).eval()
    x = torch.rand(2, 3, 64, 64)

    with torch.no_grad():
        z1 = model.encode(x)
        z2 = model.encode(x)

    assert torch.equal(z1, z2)
