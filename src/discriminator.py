"""Convolutional discriminator for 64x64 RGB images."""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class Discriminator(nn.Module):
    """A discriminator trained from scratch on 64x64 RGB images."""

    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                spectral_norm(
                    nn.Conv2d(cin, cout, kernel_size=4, stride=2, padding=1)
                ),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.features = nn.Sequential(
            block(in_channels, base_channels),          # 64 -> 32
            block(base_channels, base_channels * 2),   # 32 -> 16
            block(base_channels * 2, base_channels * 4),  # 16 -> 8
            block(base_channels * 4, base_channels * 8),  # 8 -> 4
        )

        self.classifier = spectral_norm(
            nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1)
        )

    def forward(self, x):
        features = self.features(x)
        logits = self.classifier(features)
        return logits.view(x.size(0))
