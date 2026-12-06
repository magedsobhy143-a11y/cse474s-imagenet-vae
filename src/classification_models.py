"""Model architectures for the classification experiments."""

import torch
import torch.nn as nn

from vae import Encoder, VAE


class LinearProbe(nn.Module):
    """Linear classifier operating on frozen VAE latent means."""

    def __init__(self, latent_dim, num_classes):
        super().__init__()
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        return self.classifier(x)


class MLPProbe(nn.Module):
    """MLP classifier operating on frozen VAE latent means."""

    def __init__(self, latent_dim, hidden_dim, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


class FineTunedClassifier(nn.Module):
    """Classification head attached to a pretrained VAE encoder."""

    def __init__(self, pretrained_vae, num_classes):
        super().__init__()
        self.encoder = pretrained_vae.encoder
        self.classifier = nn.Linear(
            self.encoder.fc_mu.out_features,
            num_classes
        )

    def forward(self, x):
        mu, logvar = self.encoder(x)
        return self.classifier(mu)


class SupervisedBaseline(nn.Module):
    """Classifier with a randomly initialized VAE-style encoder."""

    def __init__(self, latent_dim, num_classes):
        super().__init__()
        self.encoder = Encoder(latent=latent_dim)
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        return self.classifier(mu)


def create_finetuned_model(
    state_dict,
    latent_dim,
    num_classes,
    device
):
    """Create a fine-tuning model from pretrained VAE weights."""

    pretrained_vae = VAE(latent=latent_dim)
    pretrained_vae.load_state_dict(state_dict, strict=True)

    model = FineTunedClassifier(
        pretrained_vae=pretrained_vae,
        num_classes=num_classes
    )

    for parameter in model.parameters():
        parameter.requires_grad_(True)

    return model.to(device)


def create_resnet18(num_classes, pretrained=True, device=None):
    """Create ResNet-18 with a classification head for the target classes."""

    from torchvision.models import resnet18, ResNet18_Weights

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    if device is not None:
        model = model.to(device)

    return model
