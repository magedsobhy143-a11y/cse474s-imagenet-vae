"""Convolutional VAE for 64x64 RGB images (inputs in [0, 1])."""
import torch
import torch.nn as nn


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 4, 2, 1),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True),
    )


def deconv_block(cin, cout):
    return nn.Sequential(
        nn.ConvTranspose2d(cin, cout, 4, 2, 1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    """64x64x3 image -> (mu, logvar), each of size `latent`."""

    def __init__(self, latent=128):
        super().__init__()
        self.conv = nn.Sequential(
            conv_block(3, 32),     # 32x32
            conv_block(32, 64),    # 16x16
            conv_block(64, 128),   # 8x8
            conv_block(128, 256),  # 4x4
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 10.0)
        return mu, logvar


class Decoder(nn.Module):
    """latent vector -> 64x64x3 image in [0, 1]."""

    def __init__(self, latent=128):
        super().__init__()
        self.fc = nn.Linear(latent, 256 * 4 * 4)
        self.net = nn.Sequential(
            deconv_block(256, 128),               # 8x8
            deconv_block(128, 64),                # 16x16
            deconv_block(64, 32),                 # 32x32
            nn.ConvTranspose2d(32, 3, 4, 2, 1),   # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, 4, 4)
        return self.net(h)


class VAE(nn.Module):
    def __init__(self, latent=128):
        super().__init__()
        self.latent = latent
        self.encoder = Encoder(latent)
        self.decoder = Decoder(latent)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


def vae_loss(x, xhat, mu, logvar, beta):
    """Returns (total, recon, kl), all averaged over the batch.

    recon = sum of squared errors per image
            (Gaussian likelihood with fixed variance 0.5)
    kl    = KL( N(mu, sigma^2) || N(0, I) ), summed over latent dims
    total = recon + beta * kl   (beta = 1 gives the negative ELBO)
    """
    n = x.size(0)
    recon = ((xhat - x) ** 2).sum() / n
    kl_terms = 1 + logvar - mu.pow(2) - logvar.exp()
    kl = -0.5 * kl_terms.sum() / n
    return recon + beta * kl, recon, kl
