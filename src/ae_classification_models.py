import torch
import torch.nn as nn

from autoencoder import Autoencoder


class FrozenLinearProbe(nn.Module):
    """Linear classifier using frozen deterministic-AE features."""

    def __init__(self, encoder, latent_dim=256, num_classes=10):
        super().__init__()
        self.encoder = encoder

        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        self.classifier = nn.Linear(latent_dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        # Keep encoder BatchNorm running statistics fixed.
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            features = self.encoder(x)
        return self.classifier(features)


class FrozenMLPProbe(nn.Module):
    """MLP classifier using frozen deterministic-AE features."""

    def __init__(
        self,
        encoder,
        latent_dim=256,
        hidden_dim=128,
        num_classes=10
    ):
        super().__init__()
        self.encoder = encoder

        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            features = self.encoder(x)
        return self.classifier(features)


class FineTunedAEClassifier(nn.Module):
    """Classification model initialized from a trained deterministic AE."""

    def __init__(self, encoder, latent_dim=256, num_classes=10):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        return self.classifier(features)


class SupervisedAEClassifier(nn.Module):
    """Same encoder architecture, randomly initialized."""

    def __init__(self, latent_dim=256, num_classes=10):
        super().__init__()
        random_autoencoder = Autoencoder(latent=latent_dim)
        self.encoder = random_autoencoder.encoder
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        return self.classifier(features)


def load_pretrained_ae_encoder(checkpoint_path, latent_dim=256):
    """Load only the deterministic AE encoder from its checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    autoencoder = Autoencoder(latent=latent_dim)
    autoencoder.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    return autoencoder.encoder


def create_frozen_linear_probe(
    checkpoint_path,
    latent_dim=256,
    num_classes=10
):
    encoder = load_pretrained_ae_encoder(
        checkpoint_path,
        latent_dim
    )
    return FrozenLinearProbe(
        encoder,
        latent_dim,
        num_classes
    )


def create_frozen_mlp_probe(
    checkpoint_path,
    latent_dim=256,
    hidden_dim=128,
    num_classes=10
):
    encoder = load_pretrained_ae_encoder(
        checkpoint_path,
        latent_dim
    )
    return FrozenMLPProbe(
        encoder,
        latent_dim,
        hidden_dim,
        num_classes
    )


def create_finetuned_ae_classifier(
    checkpoint_path,
    latent_dim=256,
    num_classes=10
):
    encoder = load_pretrained_ae_encoder(
        checkpoint_path,
        latent_dim
    )
    return FineTunedAEClassifier(
        encoder,
        latent_dim,
        num_classes
    )


def create_supervised_ae_classifier(
    latent_dim=256,
    num_classes=10
):
    return SupervisedAEClassifier(
        latent_dim,
        num_classes
    )


def create_resnet18(num_classes=10, pretrained=True):
    """ImageNet-pretrained ResNet-18 reference model."""

    from torchvision.models import resnet18, ResNet18_Weights

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model
