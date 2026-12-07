"""Deterministic convolutional Autoencoder for 64x64 RGB images."""

import torch
import torch.nn as nn


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True),
    )


def deconv_block(cin, cout):
    return nn.Sequential(
        nn.ConvTranspose2d(
            cin, cout, kernel_size=4, stride=2, padding=1
        ),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    """64x64 RGB image -> deterministic latent vector."""

    def __init__(self, latent=256):
        super().__init__()

        self.conv = nn.Sequential(
            conv_block(3, 32),       # 32x32
            conv_block(32, 64),      # 16x16
            conv_block(64, 128),     # 8x8
            conv_block(128, 256),    # 4x4
        )

        self.fc = nn.Linear(256 * 4 * 4, latent)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        z = self.fc(h)
        return z


class Decoder(nn.Module):
    """Deterministic latent vector -> 64x64 RGB reconstruction."""

    def __init__(self, latent=256):
        super().__init__()

        self.fc = nn.Linear(latent, 256 * 4 * 4)

        self.net = nn.Sequential(
            deconv_block(256, 128),              # 8x8
            deconv_block(128, 64),                # 16x16
            deconv_block(64, 32),                 # 32x32
            nn.ConvTranspose2d(32, 3, 4, 2, 1),  # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, 4, 4)
        return self.net(h)


class Autoencoder(nn.Module):
    """Standard deterministic convolutional Autoencoder."""

    def __init__(self, latent=256):
        super().__init__()

        self.latent = latent
        self.encoder = Encoder(latent)
        self.decoder = Decoder(latent)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)


def autoencoder_loss(x, xhat):
    """Mean squared reconstruction error."""
    return nn.functional.mse_loss(xhat, x, reduction="mean")
